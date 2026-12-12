use std::mem::swap;

use rayon::iter::{IntoParallelIterator, ParallelIterator};
use tracing::{Level, Span, instrument, span};

use crate::delegate::{UnwrapHom, WrapHom};
use crate::homomorphism::*;
use crate::prelude::*;
use crate::ring_impls::as_field::{AsField, AsFieldBase};
use crate::ring_impls::fraction::FractionFieldStore;
use crate::ring_impls::poly::dense_poly::DensePolyRing;
use crate::ring_impls::poly::*;
use crate::ring_impls::rational::*;
use crate::ring_properties::divisibility::{DivisibilityRingStore, Domain};
use crate::ring_properties::lift_poly_eval::{LiftPolyEvalRing, LiftPolyEvalRingReductionMap};
use crate::ring_properties::specialization::FiniteRingOperation;

/// Computes the resultant of two polynomials `f` and `g` over a finite field.
///
/// Usually you should use [`ComputeResultantRing::resultant()`], unless you
/// are implementing said method for a custom ring.
#[stability::unstable(feature = "enable")]
#[instrument(skip_all, level = "trace")]
pub fn resultant_finite_field<P>(ring: P, mut f: El<P>, mut g: El<P>) -> El<BaseRingStore<P>>
where
    P: RingStore + Copy,
    P::Ring: PolyRing + EuclideanRing,
    <BaseRingStore<P> as RingStore>::Ring: Domain + FiniteRing,
{
    let base_ring = ring.base_ring();
    if ring.is_zero(&g) || ring.is_zero(&f) {
        return base_ring.zero();
    }
    let mut scale = base_ring.one();
    if ring.degree(&g).unwrap() < ring.degree(&f).unwrap() {
        if ring.degree(&g).unwrap() % 2 != 0 && ring.degree(&f).unwrap() % 2 != 0 {
            base_ring.negate_inplace(&mut scale);
        }
        swap(&mut f, &mut g);
    }

    while ring.degree(&f).unwrap_or(0) >= 1 {
        assert!(ring.degree(&g).unwrap() >= ring.degree(&f).unwrap());
        let deg_g = ring.degree(&g).unwrap();
        let r = ring.euclidean_rem(g, &f);
        g = r;
        base_ring.mul_assign(
            &mut scale,
            base_ring.pow(ring.lc(&f).unwrap().clone(), deg_g - ring.degree(&g).unwrap_or(0)),
        );

        swap(&mut f, &mut g);
        if ring.degree(&g).unwrap() % 2 != 0 && ring.degree(&f).unwrap_or(0) % 2 != 0 {
            base_ring.negate_inplace(&mut scale);
        }
    }

    if ring.is_zero(&f) {
        return base_ring.zero();
    } else {
        let mut result = ring.coefficient_at(&f, 0).clone();
        result = base_ring.pow(result, ring.degree(&g).unwrap());
        base_ring.mul_assign(&mut result, scale);
        return result;
    }
}

#[instrument(skip_all, level = "trace")]
fn resultant_from_quotients<P>(poly_ring: P, f: &El<P>, g: &El<P>) -> El<BaseRingStore<P>>
where
    P: RingStore + Copy,
    P::Ring: PolyRing,
    <BaseRingStore<P> as RingStore>::Ring: LiftPolyEvalRing + Domain + SelfIso,
{
    let base_ring = poly_ring.base_ring();
    if poly_ring.is_zero(f) || poly_ring.is_zero(g) {
        return base_ring.zero();
    }
    let coeff_bound_f_ln = poly_ring
        .terms(f)
        .map(|(c, _)| base_ring.get_ring().ln_pseudo_norm(c))
        .max_by(f64::total_cmp)
        .unwrap();
    let coeff_bound_g_ln = poly_ring
        .terms(g)
        .map(|(c, _)| base_ring.get_ring().ln_pseudo_norm(c))
        .max_by(f64::total_cmp)
        .unwrap();
    let ln_max_norm = coeff_bound_f_ln * poly_ring.degree(g).unwrap() as f64 +
        coeff_bound_g_ln * poly_ring.degree(f).unwrap() as f64 +
        // this is just an estimate on the number of terms we sum up: for each column belonging to `f`, there are `deg(f)` nonzero entries, and
        // we have `deg(g)` such columns, thus the number of terms is bounded by `deg(f)^deg(g)`; similarly for `g` 
        base_ring.get_ring().ln_pseudo_norm(&base_ring.int_hom().map(poly_ring.degree(f).unwrap() as i32)) * poly_ring.degree(g).unwrap() as f64 +
        base_ring.get_ring().ln_pseudo_norm(&base_ring.int_hom().map(poly_ring.degree(g).unwrap() as i32)) * poly_ring.degree(f).unwrap() as f64;

    let work_locally = base_ring.get_ring().init_reduce_lift(ln_max_norm);
    let work_locally_ref = &work_locally;
    let count = base_ring.get_ring().prime_ideal_count(&work_locally);

    let outer_span = Span::current();
    let resultants = (0..count)
        .into_par_iter()
        .panic_fuse()
        .map(|i| {
            span!(parent: &outer_span, Level::TRACE, "resultant_mod_prime").in_scope(|| {
                let embedding = LiftPolyEvalRingReductionMap::new(base_ring.get_ring(), work_locally_ref, i);
                let new_poly_ring = DensePolyRing::new(embedding.codomain(), "X");
                let poly_ring_embedding = new_poly_ring.lifted_hom(poly_ring, &embedding);
                let local_f = poly_ring_embedding.map_ref(f);
                let local_g = poly_ring_embedding.map_ref(g);
                // the leading coefficients might vanish locally, so we must use the formal degrees
                return <_ as ComputeResultantRing>::resultant_formal(
                    &new_poly_ring,
                    local_f,
                    poly_ring.degree(f).unwrap(),
                    local_g,
                    poly_ring.degree(g).unwrap(),
                );
            })
        })
        .collect::<Vec<_>>();

    return base_ring.get_ring().lift_combine(&work_locally, &resultants);
}

/// Trait for rings that support computing resultants of polynomials
/// over the ring.
pub trait ComputeResultantRing: RingBase {
    /// Computes the resultant of `f` and `g` over the base ring.
    ///
    /// The resultant is the determinant of the linear map
    /// ```text
    ///   R[X]_deg(g)  x  R[X]_deg(f)  ->  R[X]_deg(fg),
    ///        a       ,       b       ->    af + bg
    /// ```
    /// where `R[X]_d` refers to the vector space of polynomials in `R[X]` of degree
    /// less than `d`.
    ///
    /// # Example
    /// ```rust
    /// use feanor_math::algorithms::resultant::*;
    /// use feanor_math::prelude::*;
    /// use feanor_math::ring_impls::poly::dense_poly::DensePolyRing;
    /// use feanor_math::ring_impls::poly::*;
    /// let ZZ = ZZbig;
    /// let ZZX = DensePolyRing::new(ZZ, "X");
    /// let [f] = ZZX.with_wrapped_indeterminate(|X| [X.pow_ref(2) - 2 * X + 1]);
    /// // the discrimiant is the resultant of f and f'
    /// let discriminant =
    ///     <_ as ComputeResultantRing>::resultant(&ZZX, f.clone(), derive_poly(&ZZX, &f));
    /// assert_el_eq!(ZZ, ZZ.zero(), discriminant);
    /// ```
    fn resultant<P>(poly_ring: P, f: El<P>, g: El<P>) -> Self::Element
    where
        P: RingStore + Copy,
        P::Ring: PolyRing,
        BaseRingStore<P>: RingStore<Ring = Self>;

    /// Computes the resultant of `f` and `g` w.r.t. the given formal degrees `fdeg >= deg(f)`
    /// and `gdeg >= deg(g)`, i.e. the determinant of the linear map
    /// ```text
    ///   R[X]_gdeg  x  R[X]_fdeg  ->  R[X]_(fdeg + gdeg),
    ///        a     ,      b      ->      af + bg
    /// ```
    ///
    /// It is computed from the standard resultant using the formula
    /// ```text
    ///   Res_(m, n)(f, g) = (-1)^(n (m - deg(f))) a_m^(n - deg(g)) b_n^(m - deg(f)) Res(f, g)
    /// ```
    /// where `a_m` resp. `b_n` are the (possibly zero) coefficients of `X^m` resp. `X^n`
    /// in `f` resp. `g`.
    fn resultant_formal<P>(poly_ring: P, f: El<P>, f_deg: usize, g: El<P>, g_deg: usize) -> Self::Element
    where
        P: RingStore + Copy,
        P::Ring: PolyRing,
        BaseRingStore<P>: RingStore<Ring = Self>,
    {
        let base_ring = poly_ring.base_ring();
        let (Some(actual_f_deg), Some(actual_g_deg)) = (poly_ring.degree(&f), poly_ring.degree(&g)) else {
            return base_ring.zero();
        };
        assert!(f_deg >= actual_f_deg);
        assert!(g_deg >= actual_g_deg);
        let correction = base_ring.mul(
            base_ring.pow(poly_ring.coefficient_at(&f, f_deg).clone(), g_deg - actual_g_deg),
            base_ring.pow(poly_ring.coefficient_at(&g, g_deg).clone(), f_deg - actual_f_deg),
        );
        let correction = if (g_deg * (f_deg - actual_f_deg)) % 2 == 1 {
            base_ring.neg(correction)
        } else {
            correction
        };
        if base_ring.is_zero(&correction) {
            return correction;
        }
        return base_ring.mul(Self::resultant(poly_ring, f, g), correction);
    }
}

impl<R: ?Sized + LiftPolyEvalRing + Domain + SelfIso> ComputeResultantRing for R {
    default fn resultant<P>(ring: P, f: El<P>, g: El<P>) -> El<BaseRingStore<P>>
    where
        P: RingStore + Copy,
        P::Ring: PolyRing,
        BaseRingStore<P>: RingStore<Ring = R>,
    {
        struct ComputeResultant<P>
        where
            P: RingStore + Copy,
            P::Ring: PolyRing,
            <BaseRingStore<P> as RingStore>::Ring: LiftPolyEvalRing + Domain + SelfIso,
        {
            ring: P,
            f: El<P>,
            g: El<P>,
        }
        impl<P> FiniteRingOperation<<BaseRingStore<P> as RingStore>::Ring> for ComputeResultant<P>
        where
            P: RingStore + Copy,
            P::Ring: PolyRing,
            <BaseRingStore<P> as RingStore>::Ring: LiftPolyEvalRing + Domain + SelfIso,
        {
            type Output = El<BaseRingStore<P>>;

            fn execute(self) -> Self::Output
            where
                <BaseRingStore<P> as RingStore>::Ring: FiniteRing,
            {
                let new_poly_ring = DensePolyRing::new(
                    AsField::from(AsFieldBase::promise_is_perfect_field(self.ring.base_ring())),
                    "X",
                );
                let hom = new_poly_ring.lifted_hom(
                    &self.ring,
                    WrapHom::to_delegate_ring(new_poly_ring.base_ring().get_ring()),
                );
                let result = resultant_finite_field(&new_poly_ring, hom.map(self.f), hom.map(self.g));
                return UnwrapHom::from_delegate_ring(new_poly_ring.base_ring().get_ring()).map(result);
            }

            fn fallback(self) -> Self::Output { resultant_from_quotients(self.ring, &self.f, &self.g) }
        }
        R::specialize(ComputeResultant { ring, f, g })
    }
}

impl<I> ComputeResultantRing for RationalFieldBase<I>
where
    I: RingStore,
    I::Ring: IntegerRing,
{
    fn resultant<P>(ring: P, f: El<P>, g: El<P>) -> El<BaseRingStore<P>>
    where
        P: RingStore + Copy,
        P::Ring: PolyRing,
        BaseRingStore<P>: RingStore<Ring = Self>,
    {
        if ring.is_zero(&g) || ring.is_zero(&f) {
            return ring.base_ring().zero();
        }
        let QQ = ring.base_ring();
        let ZZ: &I = QQ.base_ring();
        let f_deg = ring.degree(&f).unwrap();
        let g_deg = ring.degree(&g).unwrap();
        let f_den_lcm = ring
            .terms(&f)
            .map(|(c, _)| QQ.get_ring().den(c).clone())
            .fold(ZZ.one(), |a, b| ZZ.ideal_intersect(&a, &b));
        let g_den_lcm = ring
            .terms(&g)
            .map(|(c, _)| QQ.get_ring().den(c).clone())
            .fold(ZZ.one(), |a, b| ZZ.ideal_intersect(&a, &b));
        let ZZX = DensePolyRing::new(ZZ, "X");
        let f_int = ZZX.from_terms(ring.terms(&f).map(|(c, i)| {
            let (a, b) = (QQ.get_ring().num(c), QQ.get_ring().den(c));
            (ZZ.checked_div(&ZZ.mul_ref(&f_den_lcm, a), b).unwrap(), i)
        }));
        let g_int = ZZX.from_terms(ring.terms(&g).map(|(c, i)| {
            let (a, b) = (QQ.get_ring().num(c), QQ.get_ring().den(c));
            (ZZ.checked_div(&ZZ.mul_ref(&g_den_lcm, a), b).unwrap(), i)
        }));
        let result_unscaled = <_ as ComputeResultantRing>::resultant(&ZZX, f_int, g_int);
        return QQ.from_fraction(
            result_unscaled,
            ZZ.mul(ZZ.pow(f_den_lcm, g_deg), ZZ.pow(g_den_lcm, f_deg)),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_resultant_local_integer() {
        feanor_tracing::DelayedLogger::init_test();
        let ZZ = ZZbig;
        let ZZX = DensePolyRing::new(ZZ, "X");

        let [f, g] = ZZX.with_wrapped_indeterminate(|X| [X.pow_ref(32) + 1, X.pow_ref(2) - X - 1]);
        assert_el_eq!(
            ZZ,
            ZZ.int_hom().map(4870849),
            <_ as ComputeResultantRing>::resultant(&ZZX, f, g)
        );

        let [f, g] = ZZX.with_wrapped_indeterminate(|X| [X.pow_ref(4) - 2 * X + 2, X.pow_ref(64) + 1]);
        assert_el_eq!(
            ZZ,
            ZZ.parse("381380816531458621441", 10).unwrap(),
            <_ as ComputeResultantRing>::resultant(&ZZX, f, g)
        );

        let [f, g] = ZZX.with_wrapped_indeterminate(|X| [X.pow_ref(32) - 2 * X.pow_ref(8) + 2, X.pow_ref(512) + 1]);
        assert_el_eq!(
            ZZ,
            ZZ.pow(ZZ.parse("381380816531458621441", 10).unwrap(), 8),
            <_ as ComputeResultantRing>::resultant(&ZZX, f, g)
        );
    }

    #[test]
    fn test_resultant_leading_coeff_vanishes_locally() {
        feanor_tracing::DelayedLogger::init_test();
        let ZZ = ZZbig;
        let ZZX = DensePolyRing::new(ZZ, "X");
        let ZZXY = DensePolyRing::new(&ZZX, "Y");

        // the leading coefficient `X` of `f` vanishes at the evaluation point `X = 0`
        let X = ZZXY.inclusion().map(ZZX.indeterminate());
        let Y = ZZXY.indeterminate();
        let f = ZZXY.add(ZZXY.mul_ref(&X, &Y), ZZXY.one());
        let g = ZZXY.sub(ZZXY.sub(ZZXY.pow(Y.clone(), 3), Y), ZZXY.one());

        let [expected] = ZZX.with_wrapped_indeterminate(|X| [X.pow_ref(2) - X.pow_ref(3) - 1]);
        assert_el_eq!(ZZX, expected, <_ as ComputeResultantRing>::resultant(&ZZXY, f, g));
    }

    #[test]
    fn test_resultant_formal() {
        let ZZ = ZZbig;
        let ZZX = DensePolyRing::new(ZZ, "X");
        let [f, g] = ZZX.with_wrapped_indeterminate(|X| [X + 1, X - 2]);
        let res_formal = |f_deg, g_deg| {
            <_ as ComputeResultantRing>::resultant_formal(&ZZX, f.clone(), f_deg, g.clone(), g_deg)
        };
        assert_el_eq!(ZZ, ZZ.int_hom().map(-3), res_formal(1, 1));
        assert_el_eq!(ZZ, ZZ.int_hom().map(3), res_formal(2, 1));
        assert_el_eq!(ZZ, ZZ.int_hom().map(-3), res_formal(1, 2));
        assert_el_eq!(ZZ, ZZ.zero(), res_formal(2, 2));
    }

    #[test]
    fn test_resultant_rational_different_denominators() {
        feanor_tracing::DelayedLogger::init_test();
        let QQ = RationalField::new(ZZbig);
        let QQX = DensePolyRing::new(&QQ, "X");
        let half = QQ.invert(&QQ.int_hom().map(2)).unwrap();
        let third = QQ.invert(&QQ.int_hom().map(3)).unwrap();
        let f = QQX.sub(QQX.indeterminate(), QQX.inclusion().map_ref(&half));
        let g = QQX.sub(QQX.indeterminate(), QQX.inclusion().map_ref(&third));
        assert_el_eq!(
            QQ,
            QQ.sub(half, third),
            <_ as ComputeResultantRing>::resultant(&QQX, f, g)
        );
    }

    #[test]
    #[ignore]
    fn test_resultant_large() {
        feanor_tracing::DelayedLogger::init_test();
        let ZZ = ZZbig;
        let ZZX = DensePolyRing::new(ZZ, "X");

        let [f] = ZZX.with_wrapped_indeterminate(|X| [X.pow_ref(4) - 2 * X + 2]);
        let g = ZZX.from_terms([(ZZ.one(), 1 << 14), (ZZ.one(), 0)]);
        let result = BigIntRingBase::resultant(&ZZX, f, g);
        println!("{}", ZZ.formatted_el(&result))
    }
}
