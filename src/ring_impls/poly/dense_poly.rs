use std::alloc::{Allocator, Global};
use std::borrow::Borrow;
use std::cmp::{max, min};
use std::fmt::Debug;

use feanor_serde::newtype_struct::*;
use feanor_serde::seq::*;
use serde::de::DeserializeSeed;
use serde::{Deserializer, Serialize, Serializer};
use tracing::instrument;

use crate::BorrowClone;
use crate::algorithms::convolution::*;
use crate::algorithms::euclid::general_extended_euclid;
use crate::algorithms::interpolate::interpolate;
use crate::algorithms::poly_div::{FAST_POLY_DIV_THRESHOLD, fast_poly_div_rem, poly_div_rem, poly_rem};
use crate::algorithms::poly_gcd::PolyTFracGCDRing;
use crate::function::no_error;
use crate::prelude::*;
use crate::ring::{EnvBindingStrength, HashableElRing};
use crate::ring_impls::poly::*;
use crate::ring_properties::field::Field;
use crate::ring_properties::lift_poly_eval::{InterpolationBaseRing, LiftPolyEvalRing, ToExtRingMap};
use crate::ring_properties::serialization::*;
use crate::ring_properties::specialization::{FiniteRingOperation, FiniteRingSpecializable};
use crate::seq::*;

/// The univariate polynomial ring `R[X]`. Polynomials are stored as dense vectors of
/// coefficients, allocated by the given memory provider.
///
/// If most of the coefficients will be zero, consider using [`sparse_poly::SparsePolyRingBase`]
/// instead for improved performance.
///
/// # Example
/// ```rust
/// # use feanor_math::prelude::*;
/// # use feanor_math::homomorphism::*;
/// # use feanor_math::ring_impls::poly::*;
/// # use feanor_math::ring_impls::poly::dense_poly::*;
/// let ZZ = StaticRing::<i32>::RING;
/// let P = DensePolyRing::new(ZZ, "X");
/// let x_plus_1 = P.add(P.indeterminate(), P.int_hom().map(1));
/// let binomial_coefficients = P.pow(x_plus_1, 10);
/// assert_eq!(
///     10 * 9 * 8 * 7 * 6 / 120,
///     *P.coefficient_at(&binomial_coefficients, 5)
/// );
/// ```
/// This ring has a [`CanIsoFromTo`] to [`sparse_poly::SparsePolyRingBase`].
/// ```rust
/// # use feanor_math::assert_el_eq;
/// # use feanor_math::prelude::*;
/// # use feanor_math::homomorphism::*;
/// # use feanor_math::ring_impls::poly::*;
/// # use feanor_math::ring_impls::poly::dense_poly::*;
/// # use feanor_math::ring_impls::poly::sparse_poly::*;
/// let ZZ = StaticRing::<i32>::RING;
/// let P = DensePolyRing::new(ZZ, "X");
/// let P2 = SparsePolyRing::new(ZZ, "X");
/// let high_power_of_x = P.pow(P.indeterminate(), 10);
/// assert_el_eq!(
///     P2,
///     P2.pow(P2.indeterminate(), 10),
///     &P.can_iso(&P2).unwrap().map(high_power_of_x)
/// );
/// ```
pub struct DensePolyRingBase<
    R: RingStore,
    C: ConvolutionAlgorithm<R::Ring> = DynConvolution<'static, <R as RingStore>::Ring>,
    A: Allocator + Clone + Send + Sync = Global,
> {
    base_ring: R,
    unknown_name: &'static str,
    zero: El<R>,
    element_allocator: A,
    convolution_algorithm: C,
}

/// An element of [`DensePolyRing`].
pub struct DensePolyRingEl<R: RingStore, A: Allocator + Clone + Send + Sync = Global> {
    data: Vec<El<R>, A>,
}

/// The univariate polynomial ring `R[X]`, with polynomials being stored as dense vectors of
/// coefficients. For details, see [`DensePolyRingBase`].
pub type DensePolyRing<R, C = DynConvolution<'static, <R as RingStore>::Ring>, A = Global> =
    RingValue<DensePolyRingBase<R, C, A>>;

impl<'conv, R: RingStore> DensePolyRing<R, DynConvolution<'conv, R::Ring>, Global>
where
    R: 'conv,
{
    /// Creates a new univariate polynomial ring over the given base ring.
    ///
    /// For more details, see [`DensePolyRingBase::new()`]
    pub fn new(base_ring: R, unknown_name: &'static str) -> Self {
        RingValue::from(DensePolyRingBase::new(base_ring, unknown_name))
    }
}

impl<'conv, R: RingStore> DensePolyRingBase<R, DynConvolution<'conv, R::Ring>, Global>
where
    R: 'conv,
{
    /// Creates a new univariate polynomial ring over the given base ring.
    pub fn new(base_ring: R, unknown_name: &'static str) -> Self {
        let convolution = <R::Ring>::create_default_convolution(base_ring.clone(), None);
        Self::new_with_convolution(base_ring, unknown_name, Global, convolution)
    }
}

impl<R: RingStore, A: Allocator + Clone + Send + Sync, C: ConvolutionAlgorithm<R::Ring>> DensePolyRingBase<R, C, A> {
    /// Creates a new univariate polynomial ring over the given base ring.
    ///
    /// The given allocator will be used to allocate memory for ring elements and the
    /// given convolution to compute polynomial multiplication.
    pub fn new_with_convolution(
        base_ring: R,
        unknown_name: &'static str,
        element_allocator: A,
        convolution_algorithm: C,
    ) -> Self {
        Self::create(base_ring, unknown_name, element_allocator, convolution_algorithm)
    }

    #[stability::unstable(feature = "enable")]
    pub fn create(base_ring: R, unknown_name: &'static str, element_allocator: A, convolution_algorithm: C) -> Self {
        let zero = base_ring.zero();
        DensePolyRingBase {
            base_ring,
            unknown_name,
            zero,
            element_allocator,
            convolution_algorithm,
        }
    }
}

impl<R: RingStore, A: Allocator + Clone + Send + Sync, C: ConvolutionAlgorithm<R::Ring>> DensePolyRingBase<R, C, A> {
    #[stability::unstable(feature = "enable")]
    pub fn into_base_ring(self) -> R { self.base_ring }
}

impl<R: RingStore + Clone, A: Allocator + Clone + Send + Sync, C: ConvolutionAlgorithm<R::Ring> + Clone> Clone
    for DensePolyRingBase<R, C, A>
{
    fn clone(&self) -> Self {
        DensePolyRingBase {
            base_ring: <R as Clone>::clone(&self.base_ring),
            unknown_name: self.unknown_name,
            zero: self.base_ring.zero(),
            element_allocator: self.element_allocator.clone(),
            convolution_algorithm: self.convolution_algorithm.clone(),
        }
    }
}
impl<R: RingStore, A: Allocator + Clone + Send + Sync, C: ConvolutionAlgorithm<R::Ring>> RingBase
    for DensePolyRingBase<R, C, A>
{
    type Element = DensePolyRingEl<R, A>;

    #[instrument(skip_all, level = "trace")]
    fn add_assign_ref(&self, lhs: &mut Self::Element, rhs: &Self::Element) {
        for i in 0..min(lhs.data.len(), rhs.data.len()) {
            self.base_ring.add_assign_ref(&mut lhs.data[i], &rhs.data[i]);
        }
        for i in min(lhs.data.len(), rhs.data.len())..rhs.data.len() {
            lhs.data.push(rhs.data[i].clone());
        }
    }

    fn add_assign(&self, lhs: &mut Self::Element, rhs: Self::Element) { self.add_assign_ref(lhs, &rhs); }

    #[instrument(skip_all, level = "trace")]
    fn sub_assign_ref(&self, lhs: &mut Self::Element, rhs: &Self::Element) {
        for i in 0..min(lhs.data.len(), rhs.data.len()) {
            self.base_ring.sub_assign_ref(&mut lhs.data[i], &rhs.data[i]);
        }
        for i in min(lhs.data.len(), rhs.data.len())..rhs.data.len() {
            lhs.data.push(self.base_ring().neg(rhs.data[i].clone()));
        }
    }

    fn negate_inplace(&self, lhs: &mut Self::Element) {
        for i in 0..lhs.data.len() {
            self.base_ring.negate_inplace(&mut lhs.data[i]);
        }
    }

    fn mul_assign(&self, lhs: &mut Self::Element, rhs: Self::Element) { self.mul_assign_ref(lhs, &rhs); }

    fn mul_assign_ref(&self, lhs: &mut Self::Element, rhs: &Self::Element) { *lhs = self.mul_ref(lhs, rhs); }

    fn zero(&self) -> Self::Element {
        DensePolyRingEl {
            data: Vec::new_in(self.element_allocator.clone()),
        }
    }

    fn from_int(&self, value: i32) -> Self::Element {
        let mut result = self.zero();
        result.data.push(self.base_ring().get_ring().from_int(value));
        return result;
    }

    fn eq_el(&self, lhs: &Self::Element, rhs: &Self::Element) -> bool {
        for i in 0..min(lhs.data.len(), rhs.data.len()) {
            if !self.base_ring.eq_el(&lhs.data[i], &rhs.data[i]) {
                return false;
            }
        }
        let longer = if lhs.data.len() > rhs.data.len() { lhs } else { rhs };
        for i in min(lhs.data.len(), rhs.data.len())..longer.data.len() {
            if !self.base_ring.is_zero(&longer.data[i]) {
                return false;
            }
        }
        return true;
    }

    fn fmt_el_within<'a>(
        &self,
        value: &Self::Element,
        out: &mut std::fmt::Formatter<'a>,
        env: EnvBindingStrength,
    ) -> std::fmt::Result {
        super::generic_impls::fmt_poly(self, value, out, self.unknown_name, env)
    }

    fn fmt_el<'a>(&self, value: &Self::Element, out: &mut std::fmt::Formatter<'a>) -> std::fmt::Result {
        self.fmt_el_within(value, out, EnvBindingStrength::Weakest)
    }

    fn square(&self, value: &mut Self::Element) { *value = self.mul_ref(&value, &value); }

    #[instrument(skip_all, level = "trace")]
    fn mul_ref(&self, lhs: &Self::Element, rhs: &Self::Element) -> Self::Element {
        let lhs_len = if self.base_ring().get_ring().is_approximate() {
            lhs.data.len()
        } else {
            self.degree(lhs).map(|i| i + 1).unwrap_or(0)
        };
        let rhs_len = if self.base_ring().get_ring().is_approximate() {
            rhs.data.len()
        } else {
            self.degree(rhs).map(|i| i + 1).unwrap_or(0)
        };
        let mut result = Vec::with_capacity_in(lhs_len + rhs_len, self.element_allocator.clone());
        result.extend((0..(lhs_len + rhs_len)).map(|_| self.base_ring().zero()));
        self.convolution_algorithm.compute_convolution(
            &lhs.data[0..lhs_len],
            None,
            &rhs.data[0..rhs_len],
            None,
            &mut result[..],
            self.base_ring().get_ring(),
        );
        return DensePolyRingEl { data: result };
    }

    fn mul_assign_int(&self, lhs: &mut Self::Element, rhs: i32) {
        for i in 0..lhs.data.len() {
            self.base_ring().int_hom().mul_assign_map(lhs.data.at_mut(i), rhs);
        }
    }

    fn characteristic<I: IntegerRingStore + Copy>(&self, ZZ: I) -> Option<El<I>>
    where
        I::Ring: IntegerRing,
    {
        self.base_ring().characteristic(ZZ)
    }

    #[instrument(skip_all, level = "trace")]
    fn prod<I>(&self, els: I) -> Self::Element
    where
        I: IntoIterator,
        I::Item: Borrow<Self::Element>,
    {
        let mut elements = els.into_iter().collect::<Vec<_>>();
        if elements.len() == 0 {
            return self.one();
        }
        elements.sort_unstable_by_key(|f| self.degree(f.borrow()).unwrap_or(0));
        let mut elements = elements.into_iter().map(|f| f.into_owned()).collect::<Vec<_>>();
        // this can make it much faster; in particular, in the (not too uncommon) special case that we
        // compute the product of degree 1 polynomials, this means we actually make use of karatsuba
        // multiplication
        for i in 0..ZZi64.abs_log2_ceil(&elements.len().try_into().unwrap()).unwrap() {
            let step = 1 << i;
            for j in (0..(elements.len() - step)).step_by(2 * step) {
                let (a, b) = (&mut elements[j..(j + step + 1)]).split_at_mut(step);
                self.mul_assign_ref(&mut a[0], &b[0]);
            }
        }
        return elements.into_iter().next().unwrap();
    }

    fn is_approximate(&self) -> bool { self.base_ring().get_ring().is_approximate() }
}

impl<R: RingStore, A: Allocator + Clone + Send + Sync, C: ConvolutionAlgorithm<R::Ring>> Debug
    for DensePolyRingBase<R, C, A>
where
    R::Ring: Debug,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "({:?})[{}]", self.base_ring.get_ring(), self.unknown_name)
    }
}

impl<R, A> Debug for DensePolyRingEl<R, A>
where
    R: RingStore,
    A: Allocator + Clone + Send + Sync,
    El<R>: Debug,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("DensePolyRingEl").field(&self.data).finish()
    }
}

impl<R, A> Clone for DensePolyRingEl<R, A>
where
    R: RingStore,
    A: Allocator + Clone + Send + Sync,
{
    fn clone(&self) -> Self {
        Self {
            data: self.data.clone(),
        }
    }
}

impl<R, A, C> PartialEq for DensePolyRingBase<R, C, A>
where
    R: RingStore,
    A: Allocator + Clone + Send + Sync,
    C: ConvolutionAlgorithm<R::Ring>,
{
    fn eq(&self, other: &Self) -> bool { self.base_ring.get_ring() == other.base_ring.get_ring() }
}

/// Marker trait to signal that for this polynomial ring `P`, we want to use the
/// default implementation of the potential isomorphism `P <-> DensePolyRing` when
/// applicable.
///
/// This is currently necessary, since we want to provide a specialized implementation
/// of `DensePolyRingBase<R1, A1>: CanHomFrom<DensePolyRingBase<R2, A2>>`, but we cannot
/// currently specialize on types that still have generic parameters.
pub trait ImplGenericCanIsoFromToMarker: PolyRing {}

impl<R> ImplGenericCanIsoFromToMarker for sparse_poly::SparsePolyRingBase<R> where R: RingStore {}

impl<R, P, A, C> CanHomFrom<P> for DensePolyRingBase<R, C, A>
where
    R: RingStore,
    R::Ring: CanHomFrom<<P::BaseRing as RingStore>::Ring>,
    P: ImplGenericCanIsoFromToMarker,
    A: Allocator + Clone + Send + Sync,
    C: ConvolutionAlgorithm<R::Ring>,
{
    type Homomorphism = super::generic_impls::Homomorphism<P, DensePolyRingBase<R, C, A>>;

    fn has_canonical_hom(&self, from: &P) -> Option<Self::Homomorphism> {
        super::generic_impls::has_canonical_hom(from, self)
    }

    fn map_in(&self, from: &P, el: P::Element, hom: &Self::Homomorphism) -> Self::Element {
        super::generic_impls::map_in(from, self, el, hom)
    }
}

impl<R1, A1, R2, A2, C1, C2> CanHomFrom<DensePolyRingBase<R1, C1, A1>> for DensePolyRingBase<R2, C2, A2>
where
    R1: RingStore,
    A1: Allocator + Clone + Send + Sync,
    C1: ConvolutionAlgorithm<R1::Ring>,
    R2: RingStore,
    A2: Allocator + Clone + Send + Sync,
    C2: ConvolutionAlgorithm<R2::Ring>,
    R2::Ring: CanHomFrom<R1::Ring>,
{
    type Homomorphism = <R2::Ring as CanHomFrom<R1::Ring>>::Homomorphism;

    fn has_canonical_hom(&self, from: &DensePolyRingBase<R1, C1, A1>) -> Option<Self::Homomorphism> {
        self.base_ring()
            .get_ring()
            .has_canonical_hom(from.base_ring().get_ring())
    }

    fn map_in_ref(
        &self,
        from: &DensePolyRingBase<R1, C1, A1>,
        el: &DensePolyRingEl<R1, A1>,
        hom: &Self::Homomorphism,
    ) -> Self::Element {
        RingRef::from(self).from_terms((0..el.data.len()).map(|i| {
            (
                self.base_ring()
                    .get_ring()
                    .map_in_ref(from.base_ring().get_ring(), &el.data[i], hom),
                i,
            )
        }))
    }

    fn map_in(
        &self,
        from: &DensePolyRingBase<R1, C1, A1>,
        el: DensePolyRingEl<R1, A1>,
        hom: &Self::Homomorphism,
    ) -> Self::Element {
        self.map_in_ref(from, &el, hom)
    }
}

impl<R1, A1, R2, A2, C1, C2> CanIsoFromTo<DensePolyRingBase<R1, C1, A1>> for DensePolyRingBase<R2, C2, A2>
where
    R1: RingStore,
    A1: Allocator + Clone + Send + Sync,
    C1: ConvolutionAlgorithm<R1::Ring>,
    R2: RingStore,
    A2: Allocator + Clone + Send + Sync,
    C2: ConvolutionAlgorithm<R2::Ring>,
    R2::Ring: CanIsoFromTo<R1::Ring>,
{
    type Isomorphism = <R2::Ring as CanIsoFromTo<R1::Ring>>::Isomorphism;

    fn has_canonical_iso(&self, from: &DensePolyRingBase<R1, C1, A1>) -> Option<Self::Isomorphism> {
        self.base_ring()
            .get_ring()
            .has_canonical_iso(from.base_ring().get_ring())
    }

    fn map_out(
        &self,
        from: &DensePolyRingBase<R1, C1, A1>,
        el: DensePolyRingEl<R2, A2>,
        hom: &Self::Isomorphism,
    ) -> DensePolyRingEl<R1, A1> {
        RingRef::from(from).from_terms((0..el.data.len()).map(|i| {
            (
                self.base_ring()
                    .get_ring()
                    .map_out(from.base_ring().get_ring(), el.data[i].clone(), hom),
                i,
            )
        }))
    }
}

impl<R, P, A, C> CanIsoFromTo<P> for DensePolyRingBase<R, C, A>
where
    R: RingStore,
    R::Ring: CanIsoFromTo<<P::BaseRing as RingStore>::Ring>,
    P: ImplGenericCanIsoFromToMarker,
    A: Allocator + Clone + Send + Sync,
    C: ConvolutionAlgorithm<R::Ring>,
{
    type Isomorphism = super::generic_impls::Isomorphism<P, Self>;

    fn has_canonical_iso(&self, from: &P) -> Option<Self::Isomorphism> {
        self.base_ring()
            .get_ring()
            .has_canonical_iso(from.base_ring().get_ring())
    }

    fn map_out(&self, from: &P, el: Self::Element, iso: &Self::Isomorphism) -> P::Element {
        super::generic_impls::map_out(from, self, el, iso)
    }
}

impl<R: RingStore, A: Allocator + Clone + Send + Sync, C: ConvolutionAlgorithm<R::Ring>> RingExtension
    for DensePolyRingBase<R, C, A>
{
    type BaseRing = R;

    fn base_ring<'a>(&'a self) -> &'a Self::BaseRing { &self.base_ring }

    fn from(&self, x: El<Self::BaseRing>) -> Self::Element {
        let mut result = self.zero();
        result.data.push(x);
        return result;
    }

    fn fma_base(&self, lhs: &Self::Element, rhs: &El<Self::BaseRing>, summand: Self::Element) -> Self::Element {
        let lhs_len = self.degree(lhs).map(|d| d + 1).unwrap_or(0);
        let summand_len = self.degree(&summand).map(|d| d + 1).unwrap_or(0);
        let mut result = Vec::with_capacity_in(max(lhs_len, summand_len), self.element_allocator.clone());
        let mut summand_it = summand.data.into_iter();
        result.extend(
            summand_it
                .by_ref()
                .take(min(summand_len, lhs_len))
                .enumerate()
                .map(|(i, x)| self.base_ring().fma(&lhs.data[i], rhs, x)),
        );
        result.extend(summand_it.take(summand_len - min(summand_len, lhs_len)));
        result.extend((min(summand_len, lhs_len)..lhs_len).map(|i| self.base_ring().mul_ref(&lhs.data[i], rhs)));
        return DensePolyRingEl { data: result };
    }

    fn mul_assign_base(&self, lhs: &mut Self::Element, rhs: &El<Self::BaseRing>) {
        for c in &mut lhs.data {
            self.base_ring().mul_assign_ref(c, rhs)
        }
    }
}

/// Iterator over all terms of an element of [`DensePolyRing`].
pub struct TermIterator<'a, R>
where
    R: RingStore,
{
    iter: std::iter::Rev<std::iter::Enumerate<std::slice::Iter<'a, El<R>>>>,
    ring: &'a R,
}

impl<'a, R> Clone for TermIterator<'a, R>
where
    R: RingStore,
{
    fn clone(&self) -> Self {
        TermIterator {
            iter: self.iter.clone(),
            ring: self.ring,
        }
    }
}

impl<'a, R> Iterator for TermIterator<'a, R>
where
    R: RingStore,
{
    type Item = (&'a El<R>, usize);

    fn next(&mut self) -> Option<Self::Item> {
        while let Some((i, c)) = self.iter.next() {
            if self.ring.get_ring().is_approximate() || !self.ring.is_zero(c) {
                return Some((c, i));
            }
        }
        return None;
    }
}

impl<R, A: Allocator + Clone + Send + Sync, C: ConvolutionAlgorithm<R::Ring>> HashableElRing
    for DensePolyRingBase<R, C, A>
where
    R: RingStore,
    R::Ring: HashableElRing,
{
    fn hash<H: std::hash::Hasher>(&self, el: &Self::Element, h: &mut H) {
        let len = self.degree(el).map(|d| d + 1).unwrap_or(0);
        h.write_length_prefix(len);
        for i in 0..len {
            self.base_ring().get_ring().hash(self.coefficient_at(el, i), h);
        }
    }
}

impl<R, A: Allocator + Clone + Send + Sync, C: ConvolutionAlgorithm<R::Ring>> SerializableElementRing
    for DensePolyRingBase<R, C, A>
where
    R: RingStore,
    R::Ring: SerializableElementRing,
{
    #[instrument(skip_all, level = "trace")]
    fn deserialize<'de, D>(&self, deserializer: D) -> Result<Self::Element, D::Error>
    where
        D: Deserializer<'de>,
    {
        DeserializeSeedNewtypeStruct::new(
            "DensePoly",
            DeserializeSeedSeq::new(
                std::iter::repeat(DeserializeWithRing::new(self.base_ring())),
                Vec::new_in(self.element_allocator.clone()),
                |mut current, next| {
                    current.push(next);
                    current
                },
            ),
        )
        .deserialize(deserializer)
        .map(|data| DensePolyRingEl { data })
    }

    #[instrument(skip_all, level = "trace")]
    fn serialize<S>(&self, el: &Self::Element, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let len = self.degree(el).map(|d| d + 1).unwrap_or(0);
        SerializableNewtypeStruct::new(
            "DensePoly",
            SerializableSeq::new_with_len(
                (0..len).map(|i| SerializeWithRing::new(self.coefficient_at(el, i), self.base_ring())),
                len,
            ),
        )
        .serialize(serializer)
    }
}

impl<R, A: Allocator + Clone + Send + Sync, C: ConvolutionAlgorithm<R::Ring>> PolyRing for DensePolyRingBase<R, C, A>
where
    R: RingStore,
{
    type TermsIterator<'a>
        = TermIterator<'a, R>
    where
        Self: 'a;

    fn indeterminate(&self) -> Self::Element {
        let mut result = self.zero();
        result
            .data
            .extend([self.base_ring().zero(), self.base_ring().one()].into_iter());
        return result;
    }

    fn terms<'a>(&'a self, f: &'a Self::Element) -> TermIterator<'a, R> {
        TermIterator {
            iter: f.data.iter().enumerate().rev(),
            ring: self.base_ring(),
        }
    }

    #[instrument(skip_all, level = "trace")]
    fn add_assign_from_terms<I>(&self, lhs: &mut Self::Element, rhs: I)
    where
        I: IntoIterator<Item = (El<Self::BaseRing>, usize)>,
    {
        for (c, i) in rhs {
            if lhs.data.len() <= i {
                lhs.data.resize_with(i + 1, || self.base_ring().zero());
            }
            self.base_ring().add_assign(&mut lhs.data[i], c);
        }
    }

    fn truncate_monomials(&self, lhs: &mut Self::Element, truncated_at_degree: usize) {
        lhs.data.truncate(truncated_at_degree)
    }

    fn coefficient_at<'a>(&'a self, f: &'a Self::Element, i: usize) -> &'a El<Self::BaseRing> {
        if i < f.data.len() {
            return &f.data[i];
        } else {
            return &self.zero;
        }
    }

    #[instrument(skip_all, level = "trace")]
    fn mul_assign_monomial(&self, lhs: &mut Self::Element, rhs_power: usize) {
        _ = lhs.data.splice(0..0, (0..rhs_power).map(|_| self.base_ring().zero()));
    }

    fn degree(&self, f: &Self::Element) -> Option<usize> {
        for i in (0..f.data.len()).rev() {
            if !self.base_ring().is_zero(&f.data[i]) {
                return Some(i);
            }
        }
        return None;
    }

    fn div_rem_monic(&self, lhs: Self::Element, rhs: &Self::Element) -> (Self::Element, Self::Element) {
        assert!(
            self.base_ring()
                .is_one(self.coefficient_at(rhs, self.degree(rhs).unwrap()))
        );
        let (quo, rem) = fast_poly_div_rem(RingRef::from(self), lhs, rhs, |x| Ok(x.clone())).unwrap_or_else(no_error);
        return (quo, rem);
    }

    #[instrument(skip_all, level = "trace")]
    fn evaluate<S, H>(&self, f: &Self::Element, value: &S::Element, hom: H) -> S::Element
    where
        S: ?Sized + RingBase,
        H: Homomorphism<R::Ring, S>,
    {
        let d = if self.base_ring().get_ring().is_approximate() {
            f.data.len().saturating_sub(1)
        } else {
            self.degree(f).unwrap_or(0)
        };
        let mut current = hom.map_ref(self.coefficient_at(f, d));
        for i in (0..d).rev() {
            hom.codomain().mul_assign_ref(&mut current, value);
            hom.codomain()
                .add_assign(&mut current, hom.map_ref(self.coefficient_at(f, i)));
        }
        return current;
    }
}
impl<R: RingStore, A: Allocator + Clone + Send + Sync, C: ConvolutionAlgorithm<R::Ring>> FiniteRingSpecializable
    for DensePolyRingBase<R, C, A>
{
    fn specialize<O: FiniteRingOperation<Self>>(op: O) -> O::Output { op.fallback() }
}

pub struct DensePolyRingBaseLocalComputationData<'ring, R>(
    ToExtRingMap<'ring, R::Ring>,
    Vec<El<<R::Ring as InterpolationBaseRing>::ExtendedRing<'ring>>>,
)
where
    R: RingStore,
    R::Ring: InterpolationBaseRing;

impl<R, A: Allocator + Clone + Send + Sync, C: ConvolutionAlgorithm<R::Ring>> LiftPolyEvalRing
    for DensePolyRingBase<R, C, A>
where
    R: RingStore,
    R::Ring: InterpolationBaseRing,
{
    type LocalRing<'ring>
        = <R::Ring as InterpolationBaseRing>::ExtendedRing<'ring>
    where
        Self: 'ring;

    type LocalRingBase<'ring>
        = <R::Ring as InterpolationBaseRing>::ExtendedRingBase<'ring>
    where
        Self: 'ring;

    type LocalComputationData<'ring>
        = DensePolyRingBaseLocalComputationData<'ring, R>
    where
        Self: 'ring;

    fn ln_pseudo_norm(&self, el: &<Self as RingBase>::Element) -> f64 {
        if let Some(d) = self.degree(el) {
            return d as f64;
        } else {
            return 0.0;
        }
    }

    fn init_reduce_lift<'ring>(
        &'ring self,
        ln_pseudo_norm: f64,
    ) -> <Self as LiftPolyEvalRing>::LocalComputationData<'ring> {
        let required_points = ln_pseudo_norm.ceil() as usize + 1;
        let (map, points) = ToExtRingMap::for_interpolation(self.base_ring().get_ring(), required_points);
        DensePolyRingBaseLocalComputationData(map, points)
    }

    fn prime_ideal_count<'ring>(&self, data: &<Self as LiftPolyEvalRing>::LocalComputationData<'ring>) -> usize
    where
        Self: 'ring,
    {
        data.1.len()
    }

    fn quotient_ring_at<'ring>(
        &self,
        data: &<Self as LiftPolyEvalRing>::LocalComputationData<'ring>,
        i: usize,
    ) -> <Self as LiftPolyEvalRing>::LocalRing<'ring>
    where
        Self: 'ring,
    {
        assert!(i < self.prime_ideal_count(data));
        data.0.codomain().clone()
    }

    fn reduce<'ring>(
        &self,
        data: &<Self as LiftPolyEvalRing>::LocalComputationData<'ring>,
        el: &<Self as RingBase>::Element,
    ) -> Vec<<<Self as LiftPolyEvalRing>::LocalRingBase<'ring> as RingBase>::Element>
    where
        Self: 'ring,
    {
        return data.1.iter().map(|x| self.evaluate(el, x, &data.0)).collect::<Vec<_>>();
    }

    fn lift_combine<'ring>(
        &self,
        data: &<Self as LiftPolyEvalRing>::LocalComputationData<'ring>,
        els: &[<<Self as LiftPolyEvalRing>::LocalRingBase<'ring> as RingBase>::Element],
    ) -> <Self as RingBase>::Element
    where
        Self: 'ring,
    {
        let base_ring = RingRef::from(data.0.codomain().get_ring());
        let new_ring = DensePolyRing::new(base_ring, self.unknown_name);
        let result_in_extension = interpolate(
            &new_ring,
            (&data.1).into_clone_els(),
            els.into_clone_els(),
            &self.element_allocator,
        )
        .unwrap();
        return RingRef::from(self).from_terms(
            new_ring
                .terms(&result_in_extension)
                .map(|(c, i)| (data.0.as_base_ring_el(c.clone()), i)),
        );
    }
}

impl<R, A: Allocator + Clone + Send + Sync, C: ConvolutionAlgorithm<R::Ring>> Domain for DensePolyRingBase<R, C, A>
where
    R: RingStore,
    R::Ring: Domain,
{
}

impl<R, A: Allocator + Clone + Send + Sync, C> DivisibilityRing for DensePolyRingBase<R, C, A>
where
    R: RingStore,
    R::Ring: DivisibilityRing + Domain,
    C: ConvolutionAlgorithm<R::Ring>,
{
    fn checked_div(&self, lhs: &Self::Element, rhs: &Self::Element) -> Option<Self::Element> {
        if let Some(d) = self.degree(rhs) {
            if d == 0 {
                let rhs = self.coefficient_at(rhs, 0);
                return RingRef::from(self)
                    .try_from_terms(
                        self.terms(lhs)
                            .map(|(c, i)| self.base_ring().checked_div(c, rhs).map(|c| (c, i)).ok_or(())),
                    )
                    .ok();
            } else {
                let lc = &rhs.data[d];
                let (quo, rem) = if let Some(lc_inv) = self.base_ring().invert(&lc) {
                    fast_poly_div_rem::<_, _, !>(RingRef::from(self), lhs.clone(), rhs, |x| {
                        Ok(self.base_ring().mul_ref(x, &lc_inv))
                    })
                    .ok()?
                } else {
                    fast_poly_div_rem(RingRef::from(self), lhs.clone(), rhs, |x| {
                        self.base_ring().checked_div(x, lc).ok_or(())
                    })
                    .ok()?
                };
                if self.is_zero(&rem) { Some(quo) } else { None }
            }
        } else if self.is_zero(lhs) {
            Some(self.zero())
        } else {
            None
        }
    }

    fn divides(&self, lhs: &Self::Element, rhs: &Self::Element) -> bool {
        if let Some(d) = self.degree(rhs) {
            if d == 0 {
                true
            } else {
                let lc = &rhs.data[d];
                if let Ok((_, rem)) = fast_poly_div_rem(RingRef::from(self), lhs.clone(), rhs, |x| {
                    self.base_ring().checked_div(&x, lc).ok_or(())
                }) {
                    if self.is_zero(&rem) { true } else { false }
                } else {
                    false
                }
            }
        } else if self.is_zero(lhs) {
            true
        } else {
            false
        }
    }

    fn balance_factor<'a, I>(&self, elements: I) -> Option<Self::Element>
    where
        I: Iterator<Item = &'a Self::Element>,
        Self: 'a,
    {
        self.base_ring()
            .get_ring()
            .balance_factor(elements.flat_map(|f| self.terms(f).map(|(c, _)| c)))
            .map(|c| RingRef::from(self).inclusion().map(c))
    }

    fn prepare_divisor(&self, _: &Self::Element) -> Self::PreparedDivisorData {}
}

impl<R, A, C> PrincipalIdealRing for DensePolyRingBase<R, C, A>
where
    A: Allocator + Clone + Send + Sync,
    R: RingStore,
    R::Ring: Field + PolyTFracGCDRing,
    C: ConvolutionAlgorithm<R::Ring>,
{
    fn checked_div_min(&self, lhs: &Self::Element, rhs: &Self::Element) -> Option<Self::Element> {
        // base ring is a field, so everything is fine
        if self.is_zero(rhs) && self.is_zero(lhs) {
            return Some(self.one());
        } else if self.is_zero(rhs) {
            return None;
        }
        let (quo, rem) = self.euclidean_div_rem(lhs.clone(), rhs);
        if self.is_zero(&rem) {
            return Some(quo);
        } else {
            return None;
        }
    }

    fn local_ideal_gen(&self) -> Option<Self::Element> { None }

    fn extended_ideal_gen(
        &self,
        lhs: &Self::Element,
        rhs: &Self::Element,
    ) -> (Self::Element, Self::Element, Self::Element) {
        // TODO: add to PolyTFracGCDRing
        general_extended_euclid(lhs.clone(), rhs.clone(), &RingRef::from(self))
    }

    fn ideal_gen(&self, lhs: &Self::Element, rhs: &Self::Element) -> Self::Element {
        <_ as PolyTFracGCDRing>::gcd(RingRef::from(self), lhs, rhs)
    }
}

impl<R, A, C> EuclideanRing for DensePolyRingBase<R, C, A>
where
    A: Allocator + Clone + Send + Sync,
    R: RingStore,
    R::Ring: Field + PolyTFracGCDRing,
    C: ConvolutionAlgorithm<R::Ring>,
{
    fn euclidean_div_rem(&self, lhs: Self::Element, rhs: &Self::Element) -> (Self::Element, Self::Element) {
        assert!(!self.is_zero(&rhs));
        let lc_inv = self.base_ring.invert(&rhs.data[self.degree(rhs).unwrap()]).unwrap();
        if self.degree(&lhs).unwrap_or(0).saturating_sub(self.degree(rhs).unwrap()) < FAST_POLY_DIV_THRESHOLD {
            return poly_div_rem(RingRef::from(self), lhs, rhs, |x| {
                Ok(self.base_ring().mul_ref(&x, &lc_inv))
            })
            .unwrap_or_else(no_error);
        } else {
            return fast_poly_div_rem(RingRef::from(self), lhs, rhs, |x| {
                Ok(self.base_ring().mul_ref(&x, &lc_inv))
            })
            .unwrap_or_else(no_error);
        }
    }

    fn euclidean_rem(&self, lhs: Self::Element, rhs: &Self::Element) -> Self::Element {
        assert!(!self.is_zero(&rhs));
        let lc_inv = self.base_ring.invert(&rhs.data[self.degree(rhs).unwrap()]).unwrap();
        if self.degree(&lhs).unwrap_or(0).saturating_sub(self.degree(rhs).unwrap()) < FAST_POLY_DIV_THRESHOLD {
            return poly_rem(RingRef::from(self), lhs, rhs, |x| {
                Ok(self.base_ring().mul_ref(&x, &lc_inv))
            })
            .unwrap_or_else(no_error);
        } else {
            return fast_poly_div_rem(RingRef::from(self), lhs, rhs, |x| {
                Ok(self.base_ring().mul_ref(&x, &lc_inv))
            })
            .unwrap_or_else(no_error)
            .1;
        }
    }

    fn euclidean_deg(&self, val: &Self::Element) -> Option<usize> {
        return Some(self.degree(val).map(|x| x + 1).unwrap_or(0));
    }
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use test::Bencher;

    use super::super::sparse_poly::SparsePolyRing;
    use super::*;
    use crate::algorithms::cyclotomic::cyclotomic_polynomial;
    use crate::iters::multiset_combinations;
    use crate::ring_impls::approx_real::float::Real64;
    use crate::ring_impls::extension::MonogenicExtensionStore;
    use crate::ring_impls::extension::galois_field::GaloisField;
    use crate::ring_impls::zn::zn_static::{Fp, Zn};
    use crate::ring_impls::zn::*;
    use crate::ring_properties::finite::FiniteRingStore;
    use crate::ring_properties::ordered::OrderedRingStore;

    fn edge_case_elements<P: PolyRingStore>(poly_ring: P) -> impl Iterator<Item = El<P>>
    where
        P::Ring: PolyRing,
    {
        let base_ring = poly_ring.base_ring();
        vec![
            poly_ring.from_terms([].into_iter()),
            poly_ring.from_terms([(base_ring.int_hom().map(1), 0)].into_iter()),
            poly_ring.from_terms([(base_ring.int_hom().map(1), 1)].into_iter()),
            poly_ring.from_terms([(base_ring.int_hom().map(1), 0), (base_ring.int_hom().map(1), 1)].into_iter()),
            poly_ring.from_terms([(base_ring.int_hom().map(-1), 0)].into_iter()),
            poly_ring.from_terms([(base_ring.int_hom().map(-1), 1)].into_iter()),
            poly_ring.from_terms([(base_ring.int_hom().map(-1), 0), (base_ring.int_hom().map(1), 1)].into_iter()),
            poly_ring.from_terms([(base_ring.int_hom().map(1), 0), (base_ring.int_hom().map(-1), 1)].into_iter()),
        ]
        .into_iter()
    }

    #[test]
    fn test_prod() {
        feanor_tracing::DelayedLogger::init_test();
        let poly_ring = DensePolyRing::new(ZZi64, "X");
        assert_el_eq!(
            &poly_ring,
            poly_ring.one(),
            poly_ring.prod::<[El<DensePolyRing<_>>; 0]>([])
        );

        let product =
            poly_ring.prod((0..10).map(|n| poly_ring.add(poly_ring.indeterminate(), poly_ring.inclusion().map(n))));
        assert_eq!(Some(10), poly_ring.degree(&product));
        for i in 0..10 {
            let expected = multiset_combinations(&[1; 10], 10 - i, |indices| {
                indices
                    .iter()
                    .enumerate()
                    .filter(|(_, count)| **count > 0)
                    .map(|(n, _)| n)
                    .product::<usize>()
            })
            .sum::<usize>();
            assert_eq!(expected as i64, *poly_ring.coefficient_at(&product, i));
        }
    }

    #[test]
    fn test_fma_base() {
        feanor_tracing::DelayedLogger::init_test();
        let poly_ring = DensePolyRing::new(Zn::<7>::RING, "X");
        let [f, g, h] = poly_ring.with_wrapped_indeterminate(|X| [X + 3, X.pow_ref(2) - 1, X.pow_ref(2) + 2 * X + 5]);
        assert_el_eq!(&poly_ring, h, poly_ring.get_ring().fma_base(&f, &2, g));

        let poly_ring = DensePolyRing::new(Zn::<7>::RING, "X");
        let [f, g, h] = poly_ring.with_wrapped_indeterminate(|X| {
            [
                X.pow_ref(3) + X,
                X.pow_ref(2) - 1,
                2 * X.pow_ref(3) + X.pow_ref(2) + 2 * X - 1,
            ]
        });
        assert_el_eq!(&poly_ring, h, poly_ring.get_ring().fma_base(&f, &2, g));

        let poly_ring = DensePolyRing::new(zn_64b::Zn64B::new(7), "X");
        let [f, g] = poly_ring.with_wrapped_indeterminate(|X| [3 * X.pow_ref(2) + 5, 5 * X.pow_ref(2) + 6]);
        assert_el_eq!(
            &poly_ring,
            g,
            poly_ring
                .get_ring()
                .fma_base(&f, &poly_ring.base_ring().int_hom().map(4), poly_ring.zero())
        );
    }

    #[test]
    fn test_ring_axioms() {
        feanor_tracing::DelayedLogger::init_test();
        let poly_ring = DensePolyRing::new(Zn::<7>::RING, "X");
        crate::ring::generic_tests::test_ring_axioms(&poly_ring, edge_case_elements(&poly_ring));
    }

    #[test]
    fn test_hash_axioms() {
        feanor_tracing::DelayedLogger::init_test();
        let poly_ring = DensePolyRing::new(Zn::<7>::RING, "X");
        crate::ring::generic_tests::test_hash_axioms(&poly_ring, edge_case_elements(&poly_ring));
    }

    #[test]
    fn test_poly_ring_axioms() {
        feanor_tracing::DelayedLogger::init_test();
        let poly_ring = DensePolyRing::new(Zn::<7>::RING, "X");
        super::super::generic_tests::test_poly_ring_axioms(poly_ring, 0..7);
    }

    #[test]
    fn test_divisibility_ring_axioms() {
        feanor_tracing::DelayedLogger::init_test();
        let poly_ring = DensePolyRing::new(Fp::<7>::RING, "X");
        crate::ring_properties::divisibility::generic_tests::test_divisibility_axioms(
            &poly_ring,
            edge_case_elements(&poly_ring),
        );
    }

    #[test]
    fn test_euclidean_ring_axioms() {
        feanor_tracing::DelayedLogger::init_test();
        let poly_ring = DensePolyRing::new(Fp::<7>::RING, "X");
        crate::ring_properties::pid::generic_tests::test_euclidean_ring_axioms(
            &poly_ring,
            edge_case_elements(&poly_ring),
        );
    }

    #[test]
    fn test_principal_ideal_ring_axioms() {
        feanor_tracing::DelayedLogger::init_test();
        let poly_ring = DensePolyRing::new(Fp::<7>::RING, "X");
        crate::ring_properties::pid::generic_tests::test_principal_ideal_ring_axioms(
            &poly_ring,
            edge_case_elements(&poly_ring),
        );
    }

    #[test]
    fn test_canonical_iso_axioms_different_base_ring() {
        feanor_tracing::DelayedLogger::init_test();
        let poly_ring1 = DensePolyRing::new(zn_big::ZnGB::new(StaticRing::<i128>::RING, 7), "X");
        let poly_ring2 = DensePolyRing::new(zn_64b::Zn64B::new(7), "X");
        crate::ring::generic_tests::test_hom_axioms(&poly_ring1, &poly_ring2, edge_case_elements(&poly_ring1));
        crate::ring::generic_tests::test_iso_axioms(&poly_ring1, &poly_ring2, edge_case_elements(&poly_ring1));
    }

    #[test]
    fn test_canonical_iso_sparse_poly_ring() {
        feanor_tracing::DelayedLogger::init_test();
        let poly_ring1 = SparsePolyRing::new(zn_64b::Zn64B::new(7), "X");
        let poly_ring2 = DensePolyRing::new(zn_64b::Zn64B::new(7), "X");
        crate::ring::generic_tests::test_hom_axioms(&poly_ring1, &poly_ring2, edge_case_elements(&poly_ring1));
        crate::ring::generic_tests::test_iso_axioms(&poly_ring1, &poly_ring2, edge_case_elements(&poly_ring1));
    }

    #[test]
    fn test_print() {
        feanor_tracing::DelayedLogger::init_test();
        let base_poly_ring = DensePolyRing::new(ZZi64, "X");
        let poly_ring = DensePolyRing::new(&base_poly_ring, "Y");

        let poly = poly_ring.from_terms(
            [
                (base_poly_ring.from_terms([(1, 0), (2, 2)].into_iter()), 0),
                (base_poly_ring.from_terms([(3, 0), (4, 2)].into_iter()), 2),
            ]
            .into_iter(),
        );
        assert_eq!("(4X^2 + 3)Y^2 + 2X^2 + 1", format!("{}", poly_ring.formatted_el(&poly)));

        let poly = poly_ring.from_terms(
            [
                (base_poly_ring.zero(), 0),
                (base_poly_ring.from_terms([(4, 2)].into_iter()), 2),
            ]
            .into_iter(),
        );
        assert_eq!("4X^2Y^2", format!("{}", poly_ring.formatted_el(&poly)));
    }

    #[test]
    #[ignore]
    fn test_expensive_prod() {
        feanor_tracing::DelayedLogger::init_test();
        let ring = GaloisField::new(17, 2048);
        let poly_ring = DensePolyRing::new(&ring, "X");
        let mut rng = oorandom::Rand64::new(0);
        let a = ring.random_element(|| rng.rand_u64());

        let start = Instant::now();
        let product = poly_ring.prod((0..2048).scan(a.clone(), |current, _| {
            let result = poly_ring.sub(poly_ring.indeterminate(), poly_ring.inclusion().map_ref(&current));
            *current = ring.pow(std::mem::replace(current, ring.zero()), 17);
            return Some(result);
        }));
        let end = Instant::now();

        println!("Computed product in {} ms", (end - start).as_millis());
        for i in 0..2048 {
            let coeff_wrt_basis = ring.wrt_power_basis(poly_ring.coefficient_at(&product, i));
            assert!((1..2028).all(|j| ring.base_ring().is_zero(&coeff_wrt_basis.at(j))));
        }
    }

    #[test]
    fn test_serialize() {
        feanor_tracing::DelayedLogger::init_test();
        let poly_ring = DensePolyRing::new(Zn::<7>::RING, "X");
        crate::ring_properties::serialization::generic_tests::test_serialization(
            &poly_ring,
            edge_case_elements(&poly_ring),
        );
    }

    #[test]
    fn test_evaluate_approximate_ring() {
        feanor_tracing::DelayedLogger::init_test();
        let ring = DensePolyRing::new(Real64::RING, "X");
        let [f] = ring.with_wrapped_indeterminate(|X| [X * X * X - X + 1]);
        let x = 0.47312;
        assert!(
            Real64::RING.abs((x * x * x - x + 1.0) - ring.evaluate(&f, &x, &Real64::RING.identity())) <= 0.000000001
        );
    }

    #[bench]
    fn bench_div_rem_monic(bencher: &mut Bencher) {
        feanor_tracing::DelayedLogger::init_test();
        let ZZ = ZZbig;
        let ring = DensePolyRing::new(ZZ, "X");
        let phi_n = 30 * 40;
        let n = 31 * 41;
        let cyclotomic_poly = cyclotomic_polynomial(&ring, n);
        assert!(ring.degree(&cyclotomic_poly).unwrap() == phi_n);
        bencher.iter(|| {
            let mut current = ring.pow(ring.indeterminate(), phi_n - 1);
            for _ in phi_n..=n {
                ring.mul_assign_monomial(&mut current, 1);
                current = ring.div_rem_monic(current, &cyclotomic_poly).1;
            }
            assert_el_eq!(&ring, &ring.one(), &current);
        });
    }
}
