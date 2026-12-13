use std::cmp::min;

use tracing::instrument;

use crate::algorithms::poly_factor::FactorPolyField;
use crate::algorithms::poly_factor::integer::ProbablyNotSquarefree;
use crate::algorithms::poly_gcd::PolyTFracGCDRing;
use crate::algorithms::resultant::ComputeResultantRing;
use crate::homomorphism::*;
use crate::prelude::*;
use crate::ring_impls::extension::{MonogenicExtension, MonogenicExtensionStore};
use crate::ring_impls::poly::dense_poly::DensePolyRing;
use crate::ring_impls::poly::{PolyRing, PolyRingStore};
use crate::ring_properties::field::*;
use crate::ring_properties::lift_poly_eval::InterpolationBaseRing;
use crate::ring_properties::ordered::OrderedRingStore;
use crate::ring_properties::pid::EuclideanRing;
use crate::ring_properties::specialization::FiniteRingSpecializable;

/// Factors a polynomial with coefficients in a field `K` that is a simple, finite-degree
/// field extension of a base field that supports polynomial factorization.
///
/// This uses Trager's algorithm, i.e. factors the norm of `f(X + k theta)` over `K`, where `theta`
/// is the generator of the extension and the shifts `k = 0, 1, -1, 2, -2, ...` are tried in this
/// order, until one is found for which the norm is square-free. At most `attempts` shifts are
/// tried.
///
/// If the given polynomial is square-free, this will succeed whenever `attempts` exceeds the
/// number of shifts that do not work. This number is always bounded by `deg(f)^2 [L : K]`, but
/// in practice, almost always one of the first few shifts works. In particular, passing
/// `usize::MAX` guarantees success. If the polynomial is not square-free, this will always fail
/// (i.e. return `Err`).
#[stability::unstable(feature = "enable")]
#[instrument(skip_all, level = "trace")]
pub fn poly_factor_extfield_squarefree<P>(
    LX: P,
    f: &El<P>,
    attempts: usize,
) -> Result<Vec<El<P>>, ProbablyNotSquarefree>
where
    P: RingStore,
    P::Ring: PolyRing + EuclideanRing,
    BaseRingBase<P>: Field + MonogenicExtension + PolyTFracGCDRing,
    BaseRingBase<BaseRingStore<P>>:
        PerfectField + PolyTFracGCDRing + FactorPolyField + InterpolationBaseRing + FiniteRingSpecializable + SelfIso,
{
    let L = LX.base_ring();
    let K = L.base_ring();

    assert!(LX.base_ring().is_one(LX.lc(f).unwrap()));

    let KX = DensePolyRing::new(K, "X");
    // Y will take the role of the ring generator `theta`, and `X` remains the indeterminate
    let KXY = DensePolyRing::new(KX.clone(), "Y");

    let Norm = |f: El<P>| {
        let f_over_KY = <_ as RingStore>::sum(
            &KXY,
            LX.terms(&f).map(|(c, i)| {
                let mut result = L.poly_repr(&KXY, c, KX.inclusion());
                KXY.inclusion()
                    .mul_assign_map(&mut result, KX.pow(KX.indeterminate(), i));
                result
            }),
        );
        let gen_poly = L.generating_poly(&KXY, KX.inclusion());

        return ComputeResultantRing::resultant(&KXY, f_over_KY, gen_poly);
    };

    // we want to find `k` such that `N(f(X + k theta))` remains square-free, where `theta` generates
    // `L`; there are only finitely many `k` that don't work, by the following idea:
    // Write `f = f1 ... fr` for the factorization of `f`, where `r <= d`. Then `N(f(X + k theta))` is
    // not square-free, iff there exist `i != j` and `sigma` such that `fi(X + k theta) = sigma(fj(X
    // + k theta)) = sigma(fj)(X + k sigma(theta))`. Now note that for given `i, j, sigma`, `fi(X +
    // k theta) = sigma(fj)(X + k sigma(theta))` for at most one `k`, as otherwise `fi(a (k1 - k2)
    // theta) sigma(theta)) = sigma(fj)(a (k1 - k2) sigma(theta))` for all `a in Z` (evaluation is ring
    // hom).
    //
    // Now note that `fi(X) - sigma(fj(X))` is a linear combination of `X^m` and `sigma(X^m)`, i.e. of
    // `deg(fi) + deg(fj) <= d` basic functions. The vectors `(a1 theta)^m, ..., (al theta)^m` for
    // `m <= deg(fi)` and `sigma(a1 theta)^m, ..., sigma(al theta)^m` for `m <= deg(fj)` are all
    // linearly independent (assuming `a1, ..., al` distinct and `l >= deg(fi) + deg(fj) + 2`), thus
    // `char(K) >= d + 2` (or `char(K) = 0`) implies that `fi = fj = 0`, a contradiction.
    //
    // Thus we find that there are at most `d(d + 1)/2 * [L : K]` many `k` such that `N(f(X + k theta))`
    // is not squarefree. This would even work if `k` is not an integer, but any element of `K`.
    // Note that we still require `char(K) >= d + 2` for the previous paragraph to work.
    //
    // We try `k = 0, 1, -1, 2, -2, ...` in this order, since the coefficients of `N(f(X + k theta))`
    // grow with `deg(f) [L : K] log|k|`, which dominates the cost of the following steps. Since
    // `max_bad_shifts` bounds the number of `k` that don't work, trying `max_bad_shifts + 1` values
    // is guaranteed to succeed; in practice, almost always one of the first few values works.

    let characteristic = K.characteristic(&ZZbig).unwrap();
    let max_bad_shifts = LX.degree(f).unwrap() * LX.degree(f).unwrap() * L.rank();
    // we require that all tried values of `k` are distinct in `K`
    assert!(
        ZZbig.is_zero(&characteristic)
            || ZZbig.is_gt(&characteristic, &int_cast(max_bad_shifts.try_into().unwrap(), ZZbig, ZZi64))
    );

    let shifts = (0..).map(|i: i32| if i % 2 == 0 { -(i / 2) } else { (i + 1) / 2 });
    for k in shifts.take(min(attempts, max_bad_shifts + 1)) {
        let lin_transform =
            LX.from_terms([(L.mul(L.canonical_gen(), L.int_hom().map(k)), 0), (L.one(), 1)].into_iter());
        let f_transformed = LX.evaluate(f, &lin_transform, &LX.inclusion());

        let norm_f_transformed = Norm(f_transformed.clone());
        let degree = KX.degree(&norm_f_transformed).unwrap();
        let squarefree_part = <_ as PolyTFracGCDRing>::squarefree_part(&KX, &norm_f_transformed);

        if KX.degree(&squarefree_part).unwrap() == degree {
            let lin_transform_rev =
                LX.from_terms([(L.mul(L.canonical_gen(), L.int_hom().map(-k)), 0), (L.one(), 1)].into_iter());
            let (factorization, _unit) = FactorPolyField::factor_poly(&KX, &squarefree_part);

            return Ok(factorization
                .into_iter()
                .map(|(factor, e)| {
                    assert!(e == 1);
                    let f_factor = LX
                        .normalize(PolyTFracGCDRing::gcd(
                            &LX,
                            &f_transformed,
                            &LX.lifted_hom(&KX, L.inclusion()).map(factor),
                        ))
                        .0;
                    return LX.evaluate(&f_factor, &lin_transform_rev, &LX.inclusion());
                })
                .collect());
        }
    }
    return Err(ProbablyNotSquarefree);
}

/// Factors a polynomial with coefficients in a field `K` that is a simple, finite-degree
/// field extension of a base field that supports polynomial factorization.
#[stability::unstable(feature = "enable")]
#[instrument(skip_all, level = "trace")]
pub fn poly_factor_extfield<P>(poly_ring: P, f: &El<P>) -> (Vec<(El<P>, usize)>, El<BaseRingStore<P>>)
where
    P: RingStore,
    P::Ring: PolyRing + EuclideanRing,
    BaseRingBase<P>: MonogenicExtension + PerfectField + FiniteRingSpecializable + PolyTFracGCDRing,
    BaseRingBase<BaseRingStore<P>>:
        PerfectField + PolyTFracGCDRing + FactorPolyField + FiniteRingSpecializable + InterpolationBaseRing + SelfIso,
{
    let KX = &poly_ring;

    // We use the approach outlined in Cohen's "a course in computational algebraic number theory".
    //  - Use square-free reduction to assume wlog that `f` is square-free
    //  - Observe that the factorization of `f` is the product over `gcd(f, g)` where `g` runs through
    //    the factors of `N(f)` over `QQ[X]` - assuming that `N(f)` is square-free! Here `N(f)` is the
    //    "norm" of `f`, i.e. the product `prod_sigma sigma(f)` where `sigma` runs through the
    //    embeddings `K -> CC`.
    //  - It is now left to actually compute `N(f)`, which is not so simple as we do not known the
    //    `sigma`. As it turns out, this is the resultant of `f` and `MiPo(theta)` where `theta`
    //    generates `K`

    assert!(!KX.is_zero(f));
    let mut result: Vec<(El<P>, usize)> = Vec::new();
    for (non_irred_factor, k) in <_ as PolyTFracGCDRing>::power_decomposition(KX, f) {
        for factor in poly_factor_extfield_squarefree(KX, &non_irred_factor, usize::MAX)
            .ok()
            .unwrap()
        {
            if let Some((i, _)) = result
                .iter()
                .enumerate()
                .filter(|(_, f)| KX.eq_el(&f.0, &factor))
                .next()
            {
                result[i].1 += k;
            } else {
                result.push((factor, k));
            }
        }
    }
    return (result, KX.coefficient_at(f, 0).clone());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ring_impls::as_field::{AsField, AsFieldBase};
    use crate::ring_impls::extension::extension_impl::MonogenicExtensionSparse;
    use crate::ring_impls::extension::number_field::{NumberField, NumberFieldBase};
    use crate::ring_impls::rational::RationalField;
    use crate::wrapper::RingElementWrapper;

    fn test_field() -> NumberField<AsField<MonogenicExtensionSparse<RationalField<BigIntRing>>>> {
        let QQ = RationalField::new(ZZbig);
        let modulus_vec = vec![QQ.neg_one(), QQ.zero(), QQ.zero(), QQ.zero()];
        NumberField::from(NumberFieldBase::create(AsField::from(
            AsFieldBase::promise_is_field(MonogenicExtensionSparse::new(QQ, modulus_vec)).unwrap(),
        )))
    }

    #[test]
    fn test_poly_factor_number_field() {
        feanor_tracing::DelayedLogger::init_test();
        let field = test_field();
        let poly_ring = DensePolyRing::new(field, "X");
        let zeta = RingElementWrapper::new(
            &poly_ring,
            poly_ring.inclusion().map(poly_ring.base_ring().canonical_gen()),
        );
        let irred_polys = poly_ring.with_wrapped_indeterminate(|X| {
            [
                X - &zeta,
                X + &zeta,
                X.pow_ref(2) + zeta.pow_ref(1) * X + 100,
                X.pow_ref(3) - zeta.pow_ref(3) * X + zeta.pow_ref(2),
            ]
        });
        let assert_correct_factorization = |powers: [usize; 4]| {
            let input = poly_ring.prod(
                powers
                    .iter()
                    .enumerate()
                    .map(|(i, e)| poly_ring.pow(irred_polys[i].clone(), *e)),
            );
            let (actual, _) = poly_factor_extfield(&poly_ring, &input);
            assert_eq!(powers.iter().filter(|e| **e != 0).count(), actual.len());
            for (f, e) in actual {
                if let Some((idx, _)) = irred_polys
                    .iter()
                    .enumerate()
                    .filter(|(_, g)| poly_ring.eq_el(&f, *g))
                    .next()
                {
                    assert_eq!(powers[idx], e);
                } else {
                    panic!(
                        "factorization yielded {}, which is not an expected irreducible factor",
                        poly_ring.formatted_el(&f)
                    )
                }
            }
        };

        assert_correct_factorization([1, 0, 0, 0]);
        assert_correct_factorization([1, 0, 1, 0]);
        assert_correct_factorization([1, 1, 0, 1]);
        assert_correct_factorization([1, 0, 2, 0]);
        assert_correct_factorization([0, 4, 0, 0]);
        assert_correct_factorization([1, 4, 2, 2]);
    }
}
