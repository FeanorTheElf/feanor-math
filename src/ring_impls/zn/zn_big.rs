use std::alloc::Global;
use std::borrow::Borrow;
use std::cell::OnceCell;
use std::cmp::min;
use std::fmt::Debug;
use std::marker::PhantomData;
use std::ops::Range;

use feanor_serde::dependent_tuple::DeserializeSeedDependentTuple;
use feanor_serde::newtype_struct::*;
use serde::de::{DeserializeSeed, Error};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::algorithms::convolution::*;
use crate::algorithms::int_factor::is_prime_power;
use crate::homomorphism::*;
use crate::iters::multi_cartesian_product;
use crate::prelude::*;
use crate::ring_impls::extension::MonogenicExtensionStore;
use crate::ring_impls::extension::galois_field::*;
use crate::ring_impls::zn::*;
use crate::ring_properties::divisibility::DivisibilityRing;
use crate::ring_properties::lift_poly_eval::InterpolationBaseRing;
use crate::ring_properties::ordered::OrderedRingStore;
use crate::ring_properties::serialization::*;
use crate::ring_properties::specialization::*;
use crate::seq::*;
use crate::{impl_field_wrap_unwrap_homs, impl_field_wrap_unwrap_isos};

/// Represents the ring `Z/nZ` for general integers `n`.
///
/// The `GB` in the name stands for "general Barett", which is the kind
/// of reduction internally used.
///
/// This is a general-purpose method, but note that it is required
/// that `n^3` fits into the supplied integer type.
///
/// # Performance
///
/// This implementation is optimized for use with large integer
/// rings. If the moduli are small, consider using specialized implementations
/// (like [`crate::ring_impls::zn::zn_64b::Zn64B`]), which will be much faster.
///
/// # Example
/// ```rust
/// # use feanor_math::prelude::*;
/// # use feanor_math::homomorphism::*;
/// # use feanor_math::ring_impls::zn::*;
/// # use feanor_math::ring_impls::zn::zn_big::*;
/// let R = ZnGB::new(ZZi64, 257);
/// let a = R.int_hom().map(16);
/// assert!(R.eq_el(&R.int_hom().map(-1), &R.mul_ref(&a, &a)));
/// assert!(R.is_one(&R.pow(a, 4)));
/// ```
/// However, this will panic as `2053^3 > i32::MAX`.
/// ```rust,should_panic
/// # use feanor_math::prelude::*;
/// # use feanor_math::ring_impls::zn::*;
/// # use feanor_math::ring_impls::zn::zn_big::*;
/// let R = ZnGB::new(StaticRing::<i32>::RING, 2053);
/// ```
///
/// # Canonical mappings
/// This ring has a canonical homomorphism from any integer ring
/// ```rust
/// # use feanor_math::prelude::*;
/// # use feanor_math::homomorphism::*;
/// # use feanor_math::ring_impls::zn::*;
/// # use feanor_math::ring_impls::zn::zn_big::*;
/// let R = ZnGB::new(StaticRing::<i16>::RING, 7);
/// let S = ZZbig;
/// assert!(R.eq_el(
///     &R.int_hom().map(120493),
///     &R.coerce(&S, S.int_hom().map(120493))
/// ));
/// ```
pub struct ZnGBBase<I: RingStore>
where
    I::Ring: IntegerRing,
{
    integer_ring: I,
    modulus: El<I>,
    twice_modulus: El<I>,
    modulus_plus_one: El<I>,
    inverse_modulus: El<I>,
    inverse_modulus_bitshift: usize,
    inner_product_chunk_len: usize,
}

/// Ring representing `Z/nZ`, computing the modular reductions
/// via a Barett-reduction algorithm. For details, see [`ZnGBBase`].
pub type ZnGB<I> = RingValue<ZnGBBase<I>>;

impl<I: RingStore> ZnGB<I>
where
    I::Ring: IntegerRing,
{
    pub fn new(integer_ring: I, modulus: El<I>) -> Self { RingValue::from(ZnGBBase::new(integer_ring, modulus)) }
}

impl<I: RingStore> ZnGBBase<I>
where
    I::Ring: IntegerRing,
{
    pub fn new(integer_ring: I, modulus: El<I>) -> Self {
        assert!(integer_ring.is_geq(&modulus, &integer_ring.int_hom().map(2)));

        // have k such that `2^k >= (2 * modulus)^2`
        // then `floor(2^k / modulus) * x >> k` differs at most 1 from `floor(x / modulus)`
        // if `x <= 2^k`, which is the case after multiplication
        let k = integer_ring
            .abs_log2_ceil(&integer_ring.mul_ref(&modulus, &modulus))
            .unwrap()
            + 2;
        let mod_square_bound = integer_ring.power_of_two(k);
        let inverse_modulus = integer_ring.euclidean_div(mod_square_bound, &modulus);

        // check that this expression does not overflow
        _ = integer_ring.mul_ref_snd(integer_ring.pow(modulus.clone(), 2), &inverse_modulus);

        let modulus_plus_one = integer_ring.add_ref_fst(&modulus, integer_ring.one());
        let inner_product_chunk_len = Self::compute_inner_product_chunk_len(&integer_ring, &modulus, &inverse_modulus);

        return ZnGBBase {
            inner_product_chunk_len,
            twice_modulus: integer_ring.add_ref(&modulus, &modulus),
            integer_ring,
            modulus,
            inverse_modulus,
            inverse_modulus_bitshift: k,
            modulus_plus_one,
        };
    }

    /// Reduces `0 <= n <= (2 * modulus)^2` to `0 <= n <= 2 * modulus`, while preserving its
    /// residue modulo `modulus`.
    fn bounded_reduce(&self, n: &mut El<I>) {
        self.barrett_step(n);
        debug_assert!(self.integer_ring.is_leq(&n, &self.twice_modulus));
    }

    /// Performs a single step of Barett reduction, without any assumptions on the size of `n`
    /// (except that it is nonnegative).
    ///
    /// The residue of `n` modulo `modulus` is preserved and `n` remains nonnegative. Writing
    /// `inverse_modulus = 2^k / modulus - e` with `0 <= e < 1`, the result `r` satisfies
    /// `r < modulus + n * modulus / 2^k`. In particular, `r < 2 * modulus` if `n <= 2^k`, and
    /// `2^k >= (2 * modulus)^2` by the choice of `k`.
    fn barrett_step(&self, n: &mut El<I>) {
        debug_assert!(!self.integer_ring.is_neg(&n));

        let mut subtract = self.integer_ring.mul_ref(&n, &self.inverse_modulus);
        self.integer_ring
            .euclidean_div_pow_2(&mut subtract, self.inverse_modulus_bitshift);
        self.integer_ring.mul_assign_ref(&mut subtract, &self.modulus);
        self.integer_ring.sub_assign(n, subtract);

        debug_assert!(!self.integer_ring.is_neg(&n));
    }

    /// Reduces a sum of at most `self.inner_product_chunk_len` products of elements
    /// of this ring (i.e. values `<= (2 * modulus)^2`), by chaining two Barett steps.
    ///
    /// For `n <= m * (2 * modulus)^2 <= m * 2^k`, the first step yields a value
    /// `< (m + 1) * modulus <= (2 * modulus)^2 <= 2^k` (since `m + 1 <= 4 * modulus`,
    /// guaranteed by the choice of `inner_product_chunk_len`), hence the second step yields a
    /// value `< 2 * modulus`.
    fn reduce_product_sum(&self, mut n: El<I>) -> ZnGBEl<I> {
        self.barrett_step(&mut n);
        if self.integer_ring.is_gt(&n, &self.twice_modulus) {
            self.barrett_step(&mut n);
        }
        debug_assert!(self.integer_ring.is_leq(&n, &self.twice_modulus));
        return ZnGBEl(n);
    }

    /// Computes `inner_product_chunk_len`, i.e. the number of products we can sum
    /// before reducing in [`ComputeInnerProduct::inner_product()`]. This is bounded
    /// by two conditions:
    ///  - correctness of [`ZnGBBase::reduce_product_sum()`] requires `m + 1 <= 4 * modulus`
    ///  - for integer rings of bounded size, no intermediate value may overflow; the largest one is
    ///    `m * (2 * modulus)^2 * inverse_modulus`, which is computed during the first Barett step
    fn compute_inner_product_chunk_len(integer_ring: &I, modulus: &El<I>, inverse_modulus: &El<I>) -> usize {
        const MAX_LOG2_CHUNK_LEN: usize = 30;
        // `2^(log2(n) + 1) <= 2n`, which satisfies `m + 1 <= 4n` since `n >= 2`
        let mut log2_chunk_len = min(integer_ring.abs_log2_floor(modulus).unwrap() + 1, MAX_LOG2_CHUNK_LEN);
        if let Some(representable_bits) = integer_ring.get_ring().representable_bits() {
            let used_bits = 2 * (integer_ring.abs_log2_ceil(modulus).unwrap() + 1)
                + integer_ring.abs_log2_ceil(inverse_modulus).unwrap_or(0);
            log2_chunk_len = min(log2_chunk_len, representable_bits.saturating_sub(used_bits));
        }
        return 1 << log2_chunk_len;
    }
}

pub struct ZnGBEl<I: RingStore>(/* allow it to grow up to 2 * modulus(), inclusively */ El<I>)
where
    I::Ring: IntegerRing;

impl<I> Debug for ZnGBBase<I>
where
    I: RingStore,
    I::Ring: IntegerRing,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Z/{}Z", self.integer_ring().formatted_el(self.modulus()))
    }
}

impl<I: RingStore> Debug for ZnGBEl<I>
where
    El<I>: Clone + Debug,
    I::Ring: IntegerRing,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("ZnGBEl").field(&self.0).finish()
    }
}

impl<I: RingStore> Clone for ZnGBEl<I>
where
    El<I>: Clone,
    I::Ring: IntegerRing,
{
    fn clone(&self) -> Self { ZnGBEl(self.0.clone()) }
}

impl<I: RingStore> Copy for ZnGBEl<I>
where
    El<I>: Copy,
    I::Ring: IntegerRing,
{
}

impl<I: RingStore> RingBase for ZnGBBase<I>
where
    I::Ring: IntegerRing,
{
    type Element = ZnGBEl<I>;

    fn add_assign_ref(&self, lhs: &mut Self::Element, rhs: &Self::Element) {
        debug_assert!(self.integer_ring.is_leq(&lhs.0, &self.twice_modulus));
        debug_assert!(self.integer_ring.is_leq(&rhs.0, &self.twice_modulus));

        self.integer_ring.add_assign_ref(&mut lhs.0, &rhs.0);
        if self.integer_ring.is_geq(&lhs.0, &self.twice_modulus) {
            self.integer_ring.sub_assign_ref(&mut lhs.0, &self.twice_modulus);
        }

        debug_assert!(self.integer_ring.is_leq(&lhs.0, &self.twice_modulus));
    }

    fn add_assign(&self, lhs: &mut Self::Element, rhs: Self::Element) {
        debug_assert!(self.integer_ring.is_leq(&lhs.0, &self.twice_modulus));
        debug_assert!(self.integer_ring.is_leq(&rhs.0, &self.twice_modulus));

        self.integer_ring.add_assign(&mut lhs.0, rhs.0);
        if self.integer_ring.is_geq(&lhs.0, &self.twice_modulus) {
            self.integer_ring.sub_assign_ref(&mut lhs.0, &self.twice_modulus);
        }

        debug_assert!(self.integer_ring.is_leq(&lhs.0, &self.twice_modulus));
    }

    fn sub_assign_ref(&self, lhs: &mut Self::Element, rhs: &Self::Element) {
        debug_assert!(self.integer_ring.is_leq(&lhs.0, &self.twice_modulus));
        debug_assert!(self.integer_ring.is_leq(&rhs.0, &self.twice_modulus));

        self.integer_ring.sub_assign_ref(&mut lhs.0, &rhs.0);
        if self.integer_ring.is_neg(&lhs.0) {
            self.integer_ring.add_assign_ref(&mut lhs.0, &self.twice_modulus);
        }

        debug_assert!(self.integer_ring.is_leq(&lhs.0, &self.twice_modulus));
        debug_assert!(!self.integer_ring.is_neg(&lhs.0));
    }

    fn negate_inplace(&self, lhs: &mut Self::Element) {
        debug_assert!(self.integer_ring.is_leq(&lhs.0, &self.twice_modulus));

        self.integer_ring.negate_inplace(&mut lhs.0);
        self.integer_ring.add_assign_ref(&mut lhs.0, &self.twice_modulus);

        debug_assert!(self.integer_ring.is_leq(&lhs.0, &self.twice_modulus));
        debug_assert!(!self.integer_ring.is_neg(&lhs.0));
    }

    fn mul_assign(&self, lhs: &mut Self::Element, rhs: Self::Element) {
        debug_assert!(self.integer_ring.is_leq(&lhs.0, &self.twice_modulus));
        debug_assert!(self.integer_ring.is_leq(&rhs.0, &self.twice_modulus));

        self.integer_ring.mul_assign(&mut lhs.0, rhs.0);
        self.bounded_reduce(&mut lhs.0);
    }

    fn mul_assign_ref(&self, lhs: &mut Self::Element, rhs: &Self::Element) {
        debug_assert!(self.integer_ring.is_leq(&lhs.0, &self.twice_modulus));
        debug_assert!(self.integer_ring.is_leq(&rhs.0, &self.twice_modulus));

        self.integer_ring.mul_assign_ref(&mut lhs.0, &rhs.0);
        self.bounded_reduce(&mut lhs.0);
    }

    fn inner_product<J, L, R>(&self, pairs: J) -> ZnGBEl<I>
    where
        L: Borrow<ZnGBEl<I>>,
        R: Borrow<ZnGBEl<I>>,
        J: IntoIterator<Item = (L, R)>,
    {
        let mut result = self.zero();
        let mut current = self.integer_ring.zero();
        let mut current_len = 0;
        for (l, r) in pairs {
            let (l, r) = (l.borrow(), r.borrow());
            debug_assert!(self.integer_ring.is_leq(&l.0, &self.twice_modulus));
            debug_assert!(self.integer_ring.is_leq(&r.0, &self.twice_modulus));
            current = self.integer_ring.fma(&l.0, &r.0, current);
            current_len += 1;
            if current_len == self.inner_product_chunk_len {
                let reduced = self.reduce_product_sum(std::mem::replace(&mut current, self.integer_ring.zero()));
                self.add_assign(&mut result, reduced);
                current_len = 0;
            }
        }
        if current_len > 0 {
            let reduced = self.reduce_product_sum(current);
            self.add_assign(&mut result, reduced);
        }
        return result;
    }

    fn from_int(&self, value: i32) -> Self::Element { RingRef::from(self).coerce(&StaticRing::<i32>::RING, value) }

    fn eq_el(&self, lhs: &Self::Element, rhs: &Self::Element) -> bool {
        debug_assert!(self.integer_ring.is_leq(&lhs.0, &self.twice_modulus));
        debug_assert!(self.integer_ring.is_leq(&rhs.0, &self.twice_modulus));

        if self.integer_ring.eq_el(&lhs.0, &rhs.0) {
            return true;
        }
        let difference = self.integer_ring.abs(self.integer_ring.sub_ref(&lhs.0, &rhs.0));
        return self.integer_ring.eq_el(&difference, &self.modulus)
            || self.integer_ring.eq_el(&difference, &self.twice_modulus);
    }

    fn is_zero(&self, value: &Self::Element) -> bool {
        debug_assert!(self.integer_ring.is_leq(&value.0, &self.twice_modulus));

        self.integer_ring.is_zero(&value.0)
            || self.integer_ring.eq_el(&value.0, &self.modulus)
            || self.integer_ring.eq_el(&value.0, &self.twice_modulus)
    }

    fn is_one(&self, value: &Self::Element) -> bool {
        debug_assert!(self.integer_ring.is_leq(&value.0, &self.twice_modulus));

        self.integer_ring.is_one(&value.0) || self.integer_ring.eq_el(&value.0, &self.modulus_plus_one)
    }

    fn fmt_el_within<'a>(
        &self,
        value: &Self::Element,
        out: &mut std::fmt::Formatter<'a>,
        _: EnvBindingStrength,
    ) -> std::fmt::Result {
        if self.integer_ring.is_geq(&value.0, &self.modulus) {
            let reduced_value = self.integer_ring.sub_ref(&value.0, &self.modulus);
            if self.integer_ring.eq_el(&reduced_value, &self.modulus) {
                self.integer_ring.get_ring().fmt_el(&self.integer_ring.zero(), out)
            } else {
                self.integer_ring.get_ring().fmt_el(&reduced_value, out)
            }
        } else {
            self.integer_ring.get_ring().fmt_el(&value.0, out)
        }
    }

    fn characteristic<J: RingStore + Copy>(&self, ZZ: J) -> Option<El<J>>
    where
        J::Ring: IntegerRing,
    {
        self.size(ZZ)
    }

    fn is_approximate(&self) -> bool { false }
}

impl<I: RingStore> DefaultConvolutionRing for ZnGBBase<I>
where
    I: Clone,
    I::Ring: IntegerRing,
{
    default fn create_default_convolution<'conv, S>(
        self_: S,
        len_range: Option<Range<usize>>,
    ) -> DynConvolution<'conv, Self>
    where
        S: RingStore<Ring = Self> + 'conv,
    {
        generic_impls::create_default_convolution(self_, len_range, 1)
    }
}

impl<I: RingStore> Clone for ZnGBBase<I>
where
    I: Clone,
    I::Ring: IntegerRing,
{
    fn clone(&self) -> Self {
        ZnGBBase {
            integer_ring: self.integer_ring.clone(),
            modulus: self.modulus.clone(),
            inverse_modulus: self.inverse_modulus.clone(),
            inverse_modulus_bitshift: self.inverse_modulus_bitshift,
            twice_modulus: self.twice_modulus.clone(),
            modulus_plus_one: self.modulus_plus_one.clone(),
            inner_product_chunk_len: self.inner_product_chunk_len,
        }
    }
}

impl<I: RingStore> InterpolationBaseRing for AsFieldBase<ZnGB<I>>
where
    I::Ring: IntegerRing,
{
    type ExtendedRingBase<'a>
        = GaloisFieldBaseOver<RingRef<'a, Self>, DynConvolution<'a, Self>, Global>
    where
        Self: 'a;

    type ExtendedRing<'a>
        = GaloisFieldOver<RingRef<'a, Self>, DynConvolution<'a, Self>, Global>
    where
        Self: 'a;

    fn in_base<'a, S>(&self, ext_ring: S, el: El<S>) -> Option<<Self as RingBase>::Element>
    where
        Self: 'a,
        S: RingStore<Ring = Self::ExtendedRingBase<'a>>,
    {
        let wrt_basis = ext_ring.wrt_power_basis(&el);
        if wrt_basis.iter().skip(1).all(|x| self.is_zero(&x)) {
            return Some(wrt_basis.at(0));
        } else {
            return None;
        }
    }

    fn in_extension<'a, S>(&self, ext_ring: S, el: <Self as RingBase>::Element) -> El<S>
    where
        Self: 'a,
        S: RingStore<Ring = Self::ExtendedRingBase<'a>>,
    {
        ext_ring.inclusion().map(el)
    }

    fn interpolation_points<'a>(
        &'a self,
        count: usize,
    ) -> (
        <Self as InterpolationBaseRing>::ExtendedRing<'a>,
        Vec<El<<Self as InterpolationBaseRing>::ExtendedRing<'a>>>,
    ) {
        let ring = super::generic_impls::interpolation_ring(RingRef::from(self), count);
        let ZZ = self.integer_ring();
        let modulus = if ZZ.abs_log2_ceil(self.modulus()).unwrap_or(0) <= 63 {
            int_cast(self.modulus().clone(), ZZi64, ZZ)
        } else {
            i64::MAX
        };
        let points = multi_cartesian_product(
            (0..ring.rank()).map(|_| 0..(min(count.try_into().unwrap(), modulus))),
            |values| {
                ring.from_power_basis(
                    values
                        .iter()
                        .map(|x| self.from_int_promise_reduced(int_cast(*x, ZZ, ZZi64))),
                )
            },
            |_, x| *x,
        )
        .take(count)
        .collect();
        return (ring, points);
    }
}
impl<I: RingStore> Copy for ZnGBBase<I>
where
    I: Copy,
    El<I>: Copy,
    I::Ring: IntegerRing,
{
}

impl<I: RingStore> HashableElRing for ZnGBBase<I>
where
    I::Ring: IntegerRing,
{
    fn hash<H: std::hash::Hasher>(&self, el: &Self::Element, h: &mut H) {
        self.integer_ring().hash(&self.smallest_positive_lift(el.clone()), h)
    }
}

impl<I: RingStore + Default> FromModulusCreateableZnRing for ZnGBBase<I>
where
    I::Ring: IntegerRing,
{
    fn from_modulus<F, E>(create_modulus: F) -> Result<Self, E>
    where
        F: FnOnce(&Self::IntegerRingBase) -> Result<El<Self::IntegerRing>, E>,
    {
        let ZZ = I::default();
        let modulus = create_modulus(ZZ.get_ring())?;
        Ok(Self::new(ZZ, modulus))
    }
}

impl<I: RingStore> DivisibilityRing for ZnGBBase<I>
where
    I::Ring: IntegerRing,
{
    fn checked_div(&self, lhs: &Self::Element, rhs: &Self::Element) -> Option<Self::Element> {
        super::generic_impls::checked_div(RingRef::from(self), lhs, rhs)
    }

    fn prepare_divisor(&self, _: &Self::Element) -> Self::PreparedDivisorData {}
}

impl<I: RingStore, J: RingStore> CanHomFrom<ZnGBBase<J>> for ZnGBBase<I>
where
    I::Ring: IntegerRing + CanHomFrom<J::Ring>,
    J::Ring: IntegerRing,
{
    type Homomorphism = <I::Ring as CanHomFrom<J::Ring>>::Homomorphism;

    fn has_canonical_hom(&self, from: &ZnGBBase<J>) -> Option<Self::Homomorphism> {
        let base_hom = <I::Ring as CanHomFrom<J::Ring>>::has_canonical_hom(
            self.integer_ring.get_ring(),
            from.integer_ring.get_ring(),
        )?;
        if self.integer_ring.eq_el(
            &self.modulus,
            &<I::Ring as CanHomFrom<J::Ring>>::map_in(
                self.integer_ring.get_ring(),
                from.integer_ring.get_ring(),
                from.modulus.clone(),
                &base_hom,
            ),
        ) {
            Some(base_hom)
        } else {
            None
        }
    }

    fn map_in(
        &self,
        from: &ZnGBBase<J>,
        el: <ZnGBBase<J> as RingBase>::Element,
        hom: &Self::Homomorphism,
    ) -> Self::Element {
        ZnGBEl(<I::Ring as CanHomFrom<J::Ring>>::map_in(
            self.integer_ring.get_ring(),
            from.integer_ring.get_ring(),
            el.0,
            hom,
        ))
    }
}

impl<I: RingStore> CanHomFrom<zn_64b::Zn64BBase> for ZnGBBase<I>
where
    I::Ring: IntegerRing,
{
    type Homomorphism = <zn_64b::Zn64BBase as CanIsoFromTo<ZnGBBase<I>>>::Isomorphism;

    fn has_canonical_hom(&self, from: &zn_64b::Zn64BBase) -> Option<Self::Homomorphism> { from.has_canonical_iso(self) }

    fn map_in(
        &self,
        from: &zn_64b::Zn64BBase,
        el: <zn_64b::Zn64BBase as RingBase>::Element,
        hom: &Self::Homomorphism,
    ) -> Self::Element {
        from.map_out(self, el, hom)
    }
}

impl<I: RingStore> CanIsoFromTo<zn_64b::Zn64BBase> for ZnGBBase<I>
where
    I::Ring: IntegerRing,
{
    type Isomorphism = <zn_64b::Zn64BBase as CanHomFrom<ZnGBBase<I>>>::Homomorphism;

    fn has_canonical_iso(&self, from: &zn_64b::Zn64BBase) -> Option<Self::Isomorphism> { from.has_canonical_hom(self) }

    fn map_out(
        &self,
        from: &zn_64b::Zn64BBase,
        el: Self::Element,
        iso: &Self::Isomorphism,
    ) -> <zn_64b::Zn64BBase as RingBase>::Element {
        from.map_in(self, el, iso)
    }
}

impl<I: RingStore> PartialEq for ZnGBBase<I>
where
    I::Ring: IntegerRing,
{
    fn eq(&self, other: &Self) -> bool {
        self.integer_ring.get_ring() == other.integer_ring.get_ring()
            && self.integer_ring.eq_el(&self.modulus, &other.modulus)
    }
}

impl<I: RingStore, J: RingStore> CanIsoFromTo<ZnGBBase<J>> for ZnGBBase<I>
where
    I::Ring: IntegerRing + CanIsoFromTo<J::Ring>,
    J::Ring: IntegerRing,
{
    type Isomorphism = <I::Ring as CanIsoFromTo<J::Ring>>::Isomorphism;

    fn has_canonical_iso(&self, from: &ZnGBBase<J>) -> Option<Self::Isomorphism> {
        let base_iso = <I::Ring as CanIsoFromTo<J::Ring>>::has_canonical_iso(
            self.integer_ring.get_ring(),
            from.integer_ring.get_ring(),
        )?;
        if from.integer_ring().eq_el(
            from.modulus(),
            &<I::Ring as CanIsoFromTo<J::Ring>>::map_out(
                self.integer_ring.get_ring(),
                from.integer_ring.get_ring(),
                self.modulus().clone(),
                &base_iso,
            ),
        ) {
            Some(base_iso)
        } else {
            None
        }
    }

    fn map_out(
        &self,
        from: &ZnGBBase<J>,
        el: Self::Element,
        iso: &Self::Isomorphism,
    ) -> <ZnGBBase<J> as RingBase>::Element {
        ZnGBEl(<I::Ring as CanIsoFromTo<J::Ring>>::map_out(
            self.integer_ring.get_ring(),
            from.integer_ring.get_ring(),
            el.0,
            iso,
        ))
    }
}

impl<I: RingStore, J: IntegerRing + ?Sized> CanHomFrom<J> for ZnGBBase<I>
where
    I::Ring: IntegerRing,
    J: CanIsoFromTo<I::Ring>,
{
    type Homomorphism = super::generic_impls::BigIntToZnHom<J, I::Ring, ZnGBBase<I>>;

    fn has_canonical_hom(&self, from: &J) -> Option<Self::Homomorphism> {
        super::generic_impls::has_canonical_hom_from_bigint(
            from,
            self,
            self.integer_ring.get_ring(),
            Some(&self.integer_ring.mul_ref(&self.twice_modulus, &self.twice_modulus)),
        )
    }

    fn map_in(&self, from: &J, el: J::Element, hom: &Self::Homomorphism) -> Self::Element {
        super::generic_impls::map_in_from_bigint(
            from,
            self,
            self.integer_ring.get_ring(),
            el,
            hom,
            |n| {
                debug_assert!(self.integer_ring.is_lt(&n, &self.modulus));
                ZnGBEl(n)
            },
            |mut n| {
                debug_assert!(
                    self.integer_ring
                        .is_lt(&n, &self.integer_ring.mul_ref(&self.twice_modulus, &self.twice_modulus))
                );
                self.bounded_reduce(&mut n);
                ZnGBEl(n)
            },
        )
    }
}

impl<I> Serialize for ZnGBBase<I>
where
    I: RingStore + Serialize,
    I::Ring: IntegerRing + SerializableElementRing,
{
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        SerializableNewtypeStruct::new(
            "ZnGB",
            (
                self.integer_ring(),
                SerializeWithRing::new(self.modulus(), self.integer_ring()),
            ),
        )
        .serialize(serializer)
    }
}

impl<'de, I> Deserialize<'de> for ZnGBBase<I>
where
    I: RingStore + Deserialize<'de>,
    I::Ring: IntegerRing + SerializableElementRing,
{
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let ring_cell = OnceCell::new();
        let modulus = <_ as DeserializeSeed<'de>>::deserialize(
            DeserializeSeedNewtypeStruct::new(
                "ZnGB",
                DeserializeSeedDependentTuple::new(PhantomData::<I>, |ring| {
                    ring_cell.set(ring).ok().unwrap();
                    DeserializeWithRing::new(ring_cell.get().unwrap())
                }),
            ),
            deserializer,
        )?;
        let ring = ring_cell.into_inner().unwrap();
        return Ok(ZnGB::new(ring, modulus).into());
    }
}

impl<I: RingStore> SerializableElementRing for ZnGBBase<I>
where
    I::Ring: IntegerRing + SerializableElementRing,
{
    fn deserialize<'de, D>(&self, deserializer: D) -> Result<Self::Element, D::Error>
    where
        D: Deserializer<'de>,
    {
        self.integer_ring()
            .get_ring()
            .deserialize(deserializer)
            .and_then(|x| {
                if self.integer_ring().is_neg(&x) || self.integer_ring().is_geq(&x, self.modulus()) {
                    Err(Error::custom("ring element value out of bounds for ring Z/nZ"))
                } else {
                    Ok(x)
                }
            })
            .map(|x| self.from_int_promise_reduced(x))
    }

    fn serialize<S>(&self, el: &Self::Element, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        self.integer_ring()
            .get_ring()
            .serialize(&self.smallest_positive_lift(el.clone()), serializer)
    }
}

impl<I: RingStore> FiniteRing for ZnGBBase<I>
where
    I::Ring: IntegerRing,
{
    fn random_element<G: FnMut() -> u64>(&self, rng: G) -> <Self as RingBase>::Element {
        super::generic_impls::random_element(self, rng)
    }

    fn size<J: RingStore + Copy>(&self, ZZ: J) -> Option<El<J>>
    where
        J::Ring: IntegerRing,
    {
        if ZZ.get_ring().representable_bits().is_none()
            || self.integer_ring().abs_log2_ceil(self.modulus()) < ZZ.get_ring().representable_bits()
        {
            Some(int_cast(self.modulus().clone(), ZZ, self.integer_ring()))
        } else {
            None
        }
    }
}

impl<I: RingStore> PrincipalIdealRing for ZnGBBase<I>
where
    I::Ring: IntegerRing,
{
    fn checked_div_min(&self, lhs: &Self::Element, rhs: &Self::Element) -> Option<Self::Element> {
        super::generic_impls::checked_div_min(RingRef::from(self), lhs, rhs)
    }

    fn local_ideal_gen(&self) -> Option<Self::Element> {
        if let Some((p, _)) = is_prime_power(self.integer_ring(), self.modulus()) {
            Some(RingRef::from(self).coerce(self.integer_ring(), p))
        } else {
            None
        }
    }

    fn extended_ideal_gen(
        &self,
        lhs: &Self::Element,
        rhs: &Self::Element,
    ) -> (Self::Element, Self::Element, Self::Element) {
        let (s, t, d) = self.integer_ring().extended_ideal_gen(&lhs.0, &rhs.0);
        let quo = RingRef::from(self).into_can_hom(self.integer_ring()).ok().unwrap();
        (quo.map(s), quo.map(t), quo.map(d))
    }
}

impl<I> FiniteRingSpecializable for ZnGBBase<I>
where
    I: RingStore,
    I::Ring: IntegerRing,
{
    fn specialize<O: FiniteRingOperation<Self>>(op: O) -> O::Output { op.execute() }
}

impl<I: RingStore> ZnRing for ZnGBBase<I>
where
    I::Ring: IntegerRing,
{
    type IntegerRingBase = I::Ring;
    type IntegerRing = I;

    fn integer_ring(&self) -> &Self::IntegerRing { &self.integer_ring }

    fn modulus(&self) -> &El<Self::IntegerRing> { &self.modulus }

    fn smallest_positive_lift(&self, mut el: Self::Element) -> El<Self::IntegerRing> {
        if self.integer_ring.eq_el(&el.0, &self.twice_modulus) {
            return self.integer_ring.zero();
        }
        if self.integer_ring.is_geq(&el.0, &self.modulus) {
            self.integer_ring.sub_assign_ref(&mut el.0, &self.modulus);
        }
        debug_assert!(self.integer_ring.is_lt(&el.0, &self.modulus));
        return el.0;
    }

    fn from_int_promise_reduced(&self, x: El<Self::IntegerRing>) -> Self::Element {
        debug_assert!(!self.integer_ring().is_neg(&x));
        debug_assert!(self.integer_ring().is_lt(&x, self.modulus()));
        ZnGBEl(x)
    }
}

impl_field_wrap_unwrap_homs! { <{I, J}> ZnGBBase<I>, ZnGBBase<J> where I: RingStore, I::Ring: IntegerRing, J: RingStore, J::Ring: IntegerRing }
impl_field_wrap_unwrap_isos! { <{I, J}> ZnGBBase<I>, ZnGBBase<J> where I: RingStore, I::Ring: IntegerRing, J: RingStore, J::Ring: IntegerRing }

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ring_properties::integer::BigIntRing;

    #[test]
    fn test_mul() {
        feanor_tracing::DelayedLogger::init_test();
        const ZZ: BigIntRing = ZZbig;
        let Z257 = ZnGB::new(ZZ, ZZ.int_hom().map(257));
        let x = Z257.coerce(&ZZ, ZZ.int_hom().map(256));
        assert_el_eq!(Z257, Z257.one(), Z257.mul_ref(&x, &x));
    }

    #[test]
    fn test_project() {
        feanor_tracing::DelayedLogger::init_test();
        const ZZ: StaticRing<i64> = StaticRing::RING;
        let Z17 = ZnGB::new(ZZ, 17);
        for k in 0..289 {
            assert_el_eq!(Z17, Z17.int_hom().map((289 - k) % 17), Z17.coerce(&ZZ, -k as i64));
        }
    }

    #[test]
    fn test_ring_axioms_znbase() {
        feanor_tracing::DelayedLogger::init_test();
        let ring = ZnGB::new(ZZi64, 63);
        crate::ring::generic_tests::test_ring_axioms(&ring, (0..63).map(|x| ring.int_hom().map(x)))
    }

    #[test]
    fn test_hash_axioms() {
        feanor_tracing::DelayedLogger::init_test();
        let ring = ZnGB::new(ZZi64, 63);
        crate::ring::generic_tests::test_hash_axioms(&ring, (0..63).map(|x| ring.int_hom().map(x)))
    }

    #[test]
    fn test_canonical_iso_axioms_zn_big() {
        feanor_tracing::DelayedLogger::init_test();
        let from = ZnGB::new(StaticRing::<i128>::RING, 7 * 11);
        let to = ZnGB::new(ZZbig, ZZbig.int_hom().map(7 * 11));
        crate::ring::generic_tests::test_hom_axioms(&from, &to, (0..63).map(|x| from.int_hom().map(x)));
        crate::ring::generic_tests::test_iso_axioms(&from, &to, (0..63).map(|x| from.int_hom().map(x)));
        assert!(from.can_hom(&ZnGB::new(ZZi64, 19)).is_none());
    }

    #[test]
    fn test_canonical_hom_axioms_static_int() {
        feanor_tracing::DelayedLogger::init_test();
        let from = StaticRing::<i32>::RING;
        let to = ZnGB::new(StaticRing::<i128>::RING, 7 * 11);
        crate::ring::generic_tests::test_hom_axioms(&from, to, 0..=(2 * 7 * 11));
    }

    #[test]
    fn test_zn_ring_axioms_znbase() {
        feanor_tracing::DelayedLogger::init_test();
        super::super::generic_tests::test_zn_axioms(ZnGB::new(ZZi64, 17));
        super::super::generic_tests::test_zn_axioms(ZnGB::new(ZZi64, 63));
    }

    #[test]
    fn test_zn_map_in_large_int_znbase() {
        feanor_tracing::DelayedLogger::init_test();
        super::super::generic_tests::test_map_in_large_int(ZnGB::new(ZZi64, 63));
    }

    #[test]
    fn test_zn_map_in_small_int() {
        feanor_tracing::DelayedLogger::init_test();
        let ring = ZnGB::new(ZZi64, 257);
        assert_el_eq!(ring, ring.one(), ring.coerce(&StaticRing::<i8>::RING, 1));
    }

    #[test]
    fn test_divisibility_axioms() {
        feanor_tracing::DelayedLogger::init_test();
        let R = ZnGB::new(ZZi64, 17);
        crate::ring_properties::divisibility::generic_tests::test_divisibility_axioms(
            &R,
            (0..17).map(|x| R.int_hom().map(x)),
        );
    }

    #[test]
    fn test_principal_ideal_ring_axioms() {
        feanor_tracing::DelayedLogger::init_test();
        let R = ZnGB::new(ZZi64, 17);
        crate::ring_properties::pid::generic_tests::test_principal_ideal_ring_axioms(
            &R,
            (0..17).map(|x| R.int_hom().map(x)),
        );
        let R = ZnGB::new(ZZi64, 63);
        crate::ring_properties::pid::generic_tests::test_principal_ideal_ring_axioms(
            &R,
            (0..63).map(|x| R.int_hom().map(x)),
        );
    }

    #[test]
    fn test_canonical_iso_axioms_as_field() {
        feanor_tracing::DelayedLogger::init_test();
        let R = ZnGB::new(StaticRing::<i128>::RING, 17);
        let R2 = R.clone().as_field().ok().unwrap();
        crate::ring::generic_tests::test_hom_axioms(&R, &R2, (0..17).map(|x| R.int_hom().map(x)));
        crate::ring::generic_tests::test_iso_axioms(&R, &R2, (0..17).map(|x| R.int_hom().map(x)));
        crate::ring::generic_tests::test_hom_axioms(&R2, &R, (0..17).map(|x| R2.int_hom().map(x)));
        crate::ring::generic_tests::test_iso_axioms(&R2, &R, (0..17).map(|x| R2.int_hom().map(x)));
    }

    #[test]
    fn test_canonical_iso_axioms_zn_64() {
        feanor_tracing::DelayedLogger::init_test();
        let R = ZnGB::new(StaticRing::<i128>::RING, 17);
        let R2 = zn_64b::Zn64B::new(17);
        crate::ring::generic_tests::test_hom_axioms(&R, &R2, (0..17).map(|x| R.int_hom().map(x)));
        crate::ring::generic_tests::test_iso_axioms(&R, &R2, (0..17).map(|x| R.int_hom().map(x)));
        crate::ring::generic_tests::test_hom_axioms(&R2, &R, (0..17).map(|x| R2.int_hom().map(x)));
        crate::ring::generic_tests::test_iso_axioms(&R2, &R, (0..17).map(|x| R2.int_hom().map(x)));
    }

    #[test]
    fn test_finite_field_axioms() {
        feanor_tracing::DelayedLogger::init_test();
        crate::ring_properties::finite::generic_tests::test_finite_ring_axioms(&ZnGB::new(&ZZi64, 128));
        crate::ring_properties::finite::generic_tests::test_finite_ring_axioms(&ZnGB::new(&ZZi64, 15));
        crate::ring_properties::finite::generic_tests::test_finite_ring_axioms(&ZnGB::new(
            &StaticRing::<i128>::RING,
            1 << 32,
        ));
    }

    #[test]
    fn test_serialize() {
        feanor_tracing::DelayedLogger::init_test();
        let ring = ZnGB::new(&ZZi64, 128);
        crate::ring_properties::serialization::generic_tests::test_serialization(
            ring,
            (0..128).map(|x| ring.int_hom().map(x)),
        )
    }

    #[test]
    fn test_unreduced() {
        feanor_tracing::DelayedLogger::init_test();
        let ring = ZnGB::new(
            ZZbig,
            ZZbig.prod(
                [
                    72057594035352641,
                    72057594035418113,
                    72057594036334721,
                    72057594036945793,
                ]
                .iter()
                .map(|p| int_cast(*p, ZZbig, ZZi64)),
            ),
        );
        let value = ZZbig
            .get_ring()
            .parse(
                "26959946664284515451292772736873168147996033528710027874998326058050",
                10,
            )
            .unwrap();

        let x: ZnGBEl<BigIntRing> = ZnGBEl(value);
        // this means this is a valid representative, although it is > ring.modulus()
        assert!(ZZbig.is_lt(&x.0, &ring.get_ring().twice_modulus));

        assert!(ring.is_one(&x));
        assert!(ring.is_one(&ring.mul_ref(&x, &x)));
        assert!(ring.eq_el(&x, &ring.mul_ref(&x, &x)));
        assert_eq!("1", format!("{}", ring.formatted_el(&x)));
    }

    #[test]
    fn test_serialize_deserialize() {
        feanor_tracing::DelayedLogger::init_test();
        crate::ring_properties::serialization::generic_tests::test_serialize_deserialize(ZnGB::new(ZZi64, 128).into());
        crate::ring_properties::serialization::generic_tests::test_serialize_deserialize(ZnGB::new(ZZi64, 129).into());
        crate::ring_properties::serialization::generic_tests::test_serialize_deserialize(
            ZnGB::new(ZZbig, ZZbig.power_of_two(10)).into(),
        );
    }
}
