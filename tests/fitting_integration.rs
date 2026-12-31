//! Integrationstests für `chifit` über die öffentliche API.

use chifit::nalgebra::{DVector, SMatrix, SVector};
use chifit::{
    BoundError, FitError, FitModel, GenericFitProblem, LevenbergMarquardt, ParamBound,
    ProblemError, StatsError, WeightError,
};

/// Lineares Modell `y = m * x + b` mit analytischer Jacobi-Matrix.
struct LinearModel;

impl FitModel<f64, 2> for LinearModel {
    fn eval(&self, x: &f64, p: &SVector<f64, 2>) -> f64 {
        p[0] * x + p[1]
    }

    fn jacobian_row(&self, x: &f64, _p: &SVector<f64, 2>) -> Option<[f64; 2]> {
        Some([*x, 1.0])
    }
}

/// Exponentieller Zerfall `N(t) = N0 * exp(-lambda * t) + B` (numerische Jacobi-Matrix).
struct DecayNumeric;

impl FitModel<f64, 3> for DecayNumeric {
    fn eval(&self, t: &f64, p: &SVector<f64, 3>) -> f64 {
        p[0] * (-p[1] * t).exp() + p[2]
    }
}

/// Exponentieller Zerfall `N(t) = N0 * exp(-lambda * t) + B` (analytische Jacobi-Matrix).
struct DecayAnalytical;

impl FitModel<f64, 3> for DecayAnalytical {
    fn eval(&self, t: &f64, p: &SVector<f64, 3>) -> f64 {
        p[0] * (-p[1] * t).exp() + p[2]
    }

    fn jacobian_row(&self, t: &f64, p: &SVector<f64, 3>) -> Option<[f64; 3]> {
        let e = (-p[1] * t).exp();
        Some([e, -p[0] * t * e, 1.0])
    }
}

/// Multi-Channel-Eingabetyp für komplexe Impedanzspektroskopie (Randles RC-Schaltkreis).
#[derive(Debug, Clone, Copy)]
enum ImpedanceChannel {
    Real(f64),
    Imag(f64),
}

struct RandlesModel;

impl FitModel<ImpedanceChannel, 3> for RandlesModel {
    fn eval(&self, x: &ImpedanceChannel, p: &SVector<f64, 3>) -> f64 {
        let (r_s, r_p, cap) = (p[0], p[1], p[2]);
        match *x {
            ImpedanceChannel::Real(omega) => {
                let u = omega * r_p * cap;
                r_s + r_p / (1.0 + u * u)
            }
            ImpedanceChannel::Imag(omega) => {
                let u = omega * r_p * cap;
                -(omega * r_p * r_p * cap) / (1.0 + u * u)
            }
        }
    }

    fn jacobian_row(&self, x: &ImpedanceChannel, p: &SVector<f64, 3>) -> Option<[f64; 3]> {
        let (_r_s, r_p, cap) = (p[0], p[1], p[2]);
        match *x {
            ImpedanceChannel::Real(omega) => {
                let u = omega * r_p * cap;
                let denom_sq = (1.0 + u * u).powi(2);
                Some([
                    1.0,
                    (1.0 - u * u) / denom_sq,
                    -(2.0 * omega * omega * r_p.powi(3) * cap) / denom_sq,
                ])
            }
            ImpedanceChannel::Imag(omega) => {
                let u = omega * r_p * cap;
                let denom_sq = (1.0 + u * u).powi(2);
                Some([
                    0.0,
                    -(2.0 * omega * r_p * cap) / denom_sq,
                    -(omega * r_p * r_p * (1.0 - u * u)) / denom_sq,
                ])
            }
        }
    }
}

/// 2D-Oberflächenmodell `z(x, y) = a * (x - x0)^2 + b * (y - y0)^2 + c`.
struct Paraboloid2D;

impl FitModel<(f64, f64), 5> for Paraboloid2D {
    fn eval(&self, pt: &(f64, f64), p: &SVector<f64, 5>) -> f64 {
        let (a, b, x0, y0, c) = (p[0], p[1], p[2], p[3], p[4]);
        a * (pt.0 - x0).powi(2) + b * (pt.1 - y0).powi(2) + c
    }
}

/// Global-Fitting-Eingabetyp: zwei Datensätze mit gemeinsamer Zerfallskonstante `lambda`,
/// aber individuellen Amplituden `(A1, A2)` und Offsets `(B1, B2)`.
#[derive(Debug, Clone, Copy)]
enum GlobalDataset {
    First(f64),
    Second(f64),
}

struct SharedDecayGlobalModel;

impl FitModel<GlobalDataset, 5> for SharedDecayGlobalModel {
    /// Parameter: `[lambda, A1, B1, A2, B2]`
    fn eval(&self, x: &GlobalDataset, p: &SVector<f64, 5>) -> f64 {
        let lambda = p[0];
        match *x {
            GlobalDataset::First(t) => p[1] * (-lambda * t).exp() + p[2],
            GlobalDataset::Second(t) => p[3] * (-lambda * t).exp() + p[4],
        }
    }
}

#[test]
fn linear_unweighted_and_weighted_covariance_match_closed_form() -> Result<(), FitError> {
    // Deterministisches Rauschen um y = 2.5 * x - 1.0
    let x = vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
    let noise = [0.2, -0.15, 0.3, -0.25, 0.1, -0.2];
    let y: Vec<f64> = x
        .iter()
        .zip(noise.iter())
        .map(|(&xi, &n)| 2.5 * xi - 1.0 + n)
        .collect();

    // 1. Ungewichtet: Kovarianz = s^2 * (X^T X)^-1
    let problem = GenericFitProblem::new(LinearModel, x.clone(), DVector::from_vec(y.clone()), [0.0, 0.0])?;
    let (res_uw, report_uw) = LevenbergMarquardt::new().with_xtol(1e-12).minimize(problem);
    assert!(report_uw.termination.was_successful());

    let stats_uw = res_uw.fit_statistics()?;
    assert_eq!(stats_uw.dof, 4);

    // Geschlossene Normalmatrix X^T X für y = m*x + b
    let sum_x2: f64 = x.iter().map(|v| v * v).sum();
    let sum_x: f64 = x.iter().sum();
    let n = x.len() as f64;
    let xtx = SMatrix::<f64, 2, 2>::new(sum_x2, sum_x, sum_x, n);
    let xtx_inv = xtx.try_inverse().expect("invertible 2x2 normal matrix");
    let expected_cov_uw = xtx_inv * stats_uw.reduced_chi_squared;

    for r in 0..2 {
        for c in 0..2 {
            assert!(
                (stats_uw.covariance[(r, c)] - expected_cov_uw[(r, c)]).abs() < 1e-10,
                "cov[{r},{c}] mismatch"
            );
        }
        assert!(
            (stats_uw.std_errors[r] - expected_cov_uw[(r, r)].sqrt()).abs() < 1e-10
        );
    }

    // 2. Gewichtet mit konstantem sigma = 0.25:
    // Kovarianz = 1.0 * (X^T W X)^-1 = sigma^2 * (X^T X)^-1 (unabhängig von reduced_chi_squared)
    let sigma = 0.25;
    let sigmas = DVector::from_element(x.len(), sigma);
    let problem_w = GenericFitProblem::new(LinearModel, x, DVector::from_vec(y), [0.0, 0.0])?
        .with_uncertainties(&sigmas)?;
    let (res_w, report_w) = LevenbergMarquardt::new().with_xtol(1e-12).minimize(problem_w);
    assert!(report_w.termination.was_successful());

    let stats_w = res_w.fit_statistics()?;
    let expected_cov_w = xtx_inv * (sigma * sigma);
    for r in 0..2 {
        for c in 0..2 {
            assert!(
                (stats_w.covariance[(r, c)] - expected_cov_w[(r, c)]).abs() < 1e-10,
                "weighted cov[{r},{c}] mismatch"
            );
        }
    }
    // Parameter identisch bei konstanter Gewichtung
    assert!((res_uw.params()[0] - res_w.params()[0]).abs() < 1e-10);
    assert!((res_uw.params()[1] - res_w.params()[1]).abs() < 1e-10);
    Ok(())
}

#[test]
fn numerical_and_analytical_jacobian_converge_to_same_optimum() -> Result<(), FitError> {
    let true_p = SVector::from([120.0, 0.35, 15.0]);
    let t: Vec<f64> = (0..30).map(|i| i as f64 * 0.5).collect();
    let y: Vec<f64> = t
        .iter()
        .enumerate()
        .map(|(i, &ti)| {
            let ripple = if i % 2 == 0 { 0.4 } else { -0.4 };
            DecayAnalytical.eval(&ti, &true_p) + ripple
        })
        .collect();

    let guess = [80.0, 0.15, 5.0];

    let p_num = GenericFitProblem::new(DecayNumeric, t.clone(), DVector::from_vec(y.clone()), guess)?;
    let p_ana = GenericFitProblem::new(DecayAnalytical, t, DVector::from_vec(y), guess)?;

    let (res_num, rep_num) = LevenbergMarquardt::new().with_xtol(1e-12).minimize(p_num);
    let (res_ana, rep_ana) = LevenbergMarquardt::new().with_xtol(1e-12).minimize(p_ana);

    assert!(rep_num.termination.was_successful());
    assert!(rep_ana.termination.was_successful());

    let stats_num = res_num.fit_statistics()?;
    let stats_ana = res_ana.fit_statistics()?;

    for j in 0..3 {
        assert!((res_num.params()[j] - res_ana.params()[j]).abs() < 1e-6);
        assert!((stats_num.std_errors[j] - stats_ana.std_errors[j]).abs() < 1e-5);
    }
    assert!((stats_num.reduced_chi_squared - stats_ana.reduced_chi_squared).abs() < 1e-8);
    Ok(())
}

#[test]
fn weighted_least_squares_suppresses_high_uncertainty_outlier() -> Result<(), FitError> {
    let x: Vec<f64> = (0..20).map(|i| i as f64).collect();
    let mut y: Vec<f64> = x.iter().map(|&xi| 3.0 * xi + 10.0).collect();
    let mut sigmas = vec![0.1; x.len()];

    // Massiver Ausreißer mit entsprechend großer Unsicherheit
    y[10] += 500.0;
    sigmas[10] = 1_000.0;

    let prob_uw = GenericFitProblem::new(LinearModel, x.clone(), DVector::from_vec(y.clone()), [0.0, 0.0])?;
    let (res_uw, rep_uw) = LevenbergMarquardt::new().minimize(prob_uw);
    assert!(rep_uw.termination.was_successful());

    let prob_w = GenericFitProblem::new(LinearModel, x, DVector::from_vec(y), [0.0, 0.0])?
        .with_uncertainties(&DVector::from_vec(sigmas))?;
    let (res_w, rep_w) = LevenbergMarquardt::new().minimize(prob_w);
    assert!(rep_w.termination.was_successful());

    // Ungewichtet wird stark verzerrt
    assert!((res_uw.params()[1] - 10.0).abs() > 5.0);

    // Gewichtet rekonstruiert die wahre Gerade nahezu exakt
    assert!((res_w.params()[0] - 3.0).abs() < 1e-4);
    assert!((res_w.params()[1] - 10.0).abs() < 1e-3);
    assert_eq!(res_w.inv_sigmas().len(), 20);
    assert!((res_w.sigmas()[10] - 1_000.0).abs() < 1e-9);
    Ok(())
}

#[test]
fn multi_channel_complex_impedance_fit() -> Result<(), FitError> {
    let true_p = SVector::from([15.0, 120.0, 2.5e-6]);
    let mut x_data = Vec::new();
    let mut y_data = Vec::new();
    let mut sigma_data = Vec::new();

    for i in 0..40 {
        let exp = (i as f64 / 39.0) * 5.0;
        let omega = 2.0 * std::f64::consts::PI * 10.0_f64.powf(exp);
        let ch_re = ImpedanceChannel::Real(omega);
        let ch_im = ImpedanceChannel::Imag(omega);

        let re = RandlesModel.eval(&ch_re, &true_p);
        let im = RandlesModel.eval(&ch_im, &true_p);
        let z_mag = re.hypot(im);

        x_data.push(ch_re);
        y_data.push(re);
        sigma_data.push(0.01 * z_mag);

        x_data.push(ch_im);
        y_data.push(im);
        sigma_data.push(0.01 * z_mag);
    }

    let problem = GenericFitProblem::new(
        RandlesModel,
        x_data,
        DVector::from_vec(y_data),
        [10.0, 90.0, 1.0e-6],
    )?
    .with_uncertainties(&DVector::from_vec(sigma_data))?;

    let (result, report) = LevenbergMarquardt::new()
        .with_xtol(1e-12)
        .with_patience(100)
        .minimize(problem);

    assert!(report.termination.was_successful());
    let stats = result.fit_statistics()?;
    assert_eq!(stats.dof, 80 - 3);
    assert!(stats.reduced_chi_squared < 1e-12);

    assert!((result.params()[0] - true_p[0]).abs() < 1e-6);
    assert!((result.params()[1] - true_p[1]).abs() < 1e-6);
    assert!((result.params()[2] - true_p[2]).abs() < 1e-12);
    Ok(())
}

#[test]
fn multidimensional_surface_fit() -> Result<(), FitError> {
    let true_p = SVector::from([2.0, 0.5, 1.5, -2.0, 4.0]);
    let mut pts = Vec::new();
    let mut zs = Vec::new();

    for ix in -3..=3 {
        for iy in -3..=3 {
            let pt = (ix as f64, iy as f64);
            pts.push(pt);
            zs.push(Paraboloid2D.eval(&pt, &true_p));
        }
    }

    let problem = GenericFitProblem::new(
        Paraboloid2D,
        pts,
        DVector::from_vec(zs),
        [1.0, 1.0, 0.0, 0.0, 0.0],
    )?;

    let (result, report) = LevenbergMarquardt::new().with_xtol(1e-12).minimize(problem);
    assert!(report.termination.was_successful());

    for j in 0..5 {
        assert!(
            (result.params()[j] - true_p[j]).abs() < 1e-6,
            "param[{j}] = {}, expected {}",
            result.params()[j],
            true_p[j]
        );
    }
    Ok(())
}

#[test]
fn global_fit_with_shared_and_dataset_specific_parameters() -> Result<(), FitError> {
    let true_p = SVector::from([0.4, 100.0, 10.0, 250.0, 35.0]);
    let mut x_data = Vec::new();
    let mut y_data = Vec::new();

    for i in 0..20 {
        let t = i as f64 * 0.5;
        let x1 = GlobalDataset::First(t);
        let x2 = GlobalDataset::Second(t);
        x_data.push(x1);
        y_data.push(SharedDecayGlobalModel.eval(&x1, &true_p));
        x_data.push(x2);
        y_data.push(SharedDecayGlobalModel.eval(&x2, &true_p));
    }

    let problem = GenericFitProblem::new(
        SharedDecayGlobalModel,
        x_data,
        DVector::from_vec(y_data),
        [0.2, 80.0, 5.0, 200.0, 20.0],
    )?;

    let (result, report) = LevenbergMarquardt::new().with_xtol(1e-12).minimize(problem);
    assert!(report.termination.was_successful());

    let stats = result.fit_statistics()?;
    assert_eq!(stats.dof, 40 - 5);
    for j in 0..5 {
        assert!(
            (result.params()[j] - true_p[j]).abs() < 1e-5,
            "global param[{j}] = {}, expected {}",
            result.params()[j],
            true_p[j]
        );
    }
    Ok(())
}

#[test]
fn error_propagation_via_question_mark_in_std_error_and_fit_error() {
    fn pipeline_bad_len() -> Result<(), Box<dyn std::error::Error>> {
        let _p = GenericFitProblem::new(
            LinearModel,
            vec![1.0, 2.0],
            DVector::from_vec(vec![1.0]),
            [1.0, 0.0],
        )?;
        Ok(())
    }

    fn pipeline_bad_weight() -> Result<(), FitError> {
        let _p = GenericFitProblem::new(
            LinearModel,
            vec![1.0, 2.0, 3.0],
            DVector::from_vec(vec![1.0, 2.0, 3.0]),
            [1.0, 0.0],
        )?
        .with_uncertainties(&DVector::from_vec(vec![0.1, 0.0, 0.1]))?;
        Ok(())
    }

    fn pipeline_bad_stats() -> Result<(), FitError> {
        let p = GenericFitProblem::new(
            LinearModel,
            vec![1.0, 2.0],
            DVector::from_vec(vec![1.0, 2.0]),
            [1.0, 0.0],
        )?;
        let _stats = p.fit_statistics()?;
        Ok(())
    }

    let err1 = pipeline_bad_len().err();
    assert!(err1.is_some());
    assert!(err1
        .as_ref()
        .is_some_and(|e| e.to_string().contains("length mismatch")));

    assert_eq!(
        pipeline_bad_weight().err(),
        Some(FitError::Weight(WeightError::InvalidSigma { index: 1 }))
    );

    assert_eq!(
        pipeline_bad_stats().err(),
        Some(FitError::Stats(StatsError::InsufficientDegreesOfFreedom {
            data_points: 2,
            params: 2,
        }))
    );

    // Direct ProblemError conversion check
    let bad_obs = GenericFitProblem::new(
        LinearModel,
        vec![1.0],
        DVector::from_vec(vec![f64::NAN]),
        [1.0, 0.0],
    )
    .map_err(FitError::from);
    assert_eq!(
        bad_obs.err(),
        Some(FitError::Problem(ProblemError::InvalidObservation {
            index: 0
        }))
    );
}

#[test]
fn optical_fiber_fit_with_brent_find_min_and_find_max() -> Result<(), FitError> {
    struct OpticalFiber;

    impl FitModel<f64, 6> for OpticalFiber {
        fn eval(&self, x: &f64, p: &SVector<f64, 6>) -> f64 {
            let (r_coeff, m, c, amp, mu, sigma) = (p[0], p[1], p[2], p[3], p[4], p[5]);
            r_coeff / x.powi(4) + m * x + c + amp * (-0.5 * ((x - mu) / sigma).powi(2)).exp()
        }
    }

    let true_p = SVector::from([0.4, 1.5, 0.2, 3.0, 1.38, 0.05]);
    let x_vals: Vec<f64> = (0..120).map(|i| 0.8 + i as f64 * 0.01).collect();
    let y_vals: Vec<f64> = x_vals
        .iter()
        .map(|&x| OpticalFiber.eval(&x, &true_p))
        .collect();

    let problem = GenericFitProblem::new(
        OpticalFiber,
        x_vals,
        DVector::from_vec(y_vals),
        [0.5, 0.5, 0.0, 1.0, 1.4, 0.1],
    )?;

    let (result, report) = LevenbergMarquardt::new()
        .with_xtol(1e-12)
        .with_patience(100)
        .minimize(problem);
    assert!(report.termination.was_successful());

    // Mit nur 50 Gitterpunkten (Raster ~0.012 µm) findet Brent das Transmissionsfenster
    // und den OH-Peak weit genauer als das Gitterraster.
    let (win_x, win_y) = result
        .find_min(1.4, 2.0, 50)
        .expect("transmission window minimum must exist");
    // Numerische Ableitung am Minimum muss ~0 sein: |f'(win_x)| < 1e-6
    let h = 1e-6;
    let deriv_min = (result.predict(&(win_x + h)) - result.predict(&(win_x - h))) / (2.0 * h);
    assert!(deriv_min.abs() < 1e-6, "deriv at min = {deriv_min}");
    assert!((win_y - result.predict(&win_x)).abs() < 1e-12);

    let (peak_x, peak_y) = result
        .find_max(1.2, 1.5, 50)
        .expect("OH absorption peak maximum must exist");
    let deriv_max = (result.predict(&(peak_x + h)) - result.predict(&(peak_x - h))) / (2.0 * h);
    assert!(deriv_max.abs() < 1e-5, "deriv at max = {deriv_max}");
    assert!((peak_x - 1.38).abs() < 1e-2);
    assert!((peak_y - result.predict(&peak_x)).abs() < 1e-12);
    Ok(())
}

#[test]
fn correlation_confidence_bands_and_error_propagation_match_analytical_formulas()
-> Result<(), FitError> {
    let x = vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
    let noise = [0.2, -0.15, 0.3, -0.25, 0.1, -0.2];
    let y: Vec<f64> = x
        .iter()
        .zip(noise.iter())
        .map(|(&xi, &n)| 2.5 * xi - 1.0 + n)
        .collect();

    let problem = GenericFitProblem::new(LinearModel, x, DVector::from_vec(y), [0.0, 0.0])?;
    let (res, report) = LevenbergMarquardt::new().with_xtol(1e-12).minimize(problem);
    assert!(report.termination.was_successful());

    let stats = res.fit_statistics()?;
    let c = stats.covariance;

    // 1. Korrelationsmatrix prüfen: R_00 = R_11 = 1, R_01 = C_01 / (s_0 * s_1) < 0
    let corr = stats.correlation();
    assert!((corr[(0, 0)] - 1.0).abs() < 1e-12);
    assert!((corr[(1, 1)] - 1.0).abs() < 1e-12);
    assert!((corr[(0, 1)] - corr[(1, 0)]).abs() < 1e-15);
    let expected_r01 = c[(0, 1)] / (stats.std_errors[0] * stats.std_errors[1]);
    assert!((corr[(0, 1)] - expected_r01).abs() < 1e-12);
    assert!(corr[(0, 1)] < -0.5); // Steigung und Achsenabschnitt sind bei x >= 0 negativ korreliert

    // 2. 1-Sigma-Konfidenzband für y(x0) = m*x0 + b:
    //    Var(y(x0)) = x0^2 * C_00 + 2*x0 * C_01 + C_11
    for &x0 in &[-1.5, 0.0, 2.5, 7.0] {
        let (y_pred, sigma_pred) = res
            .predict_with_uncertainty(&x0, &stats)
            .expect("finite confidence band prediction");
        let expected_var = x0 * x0 * c[(0, 0)] + 2.0 * x0 * c[(0, 1)] + c[(1, 1)];
        assert!((y_pred - res.predict(&x0)).abs() < 1e-15);
        assert!((sigma_pred - expected_var.sqrt()).abs() < 1e-11);
    }

    // 3. Gaußsche Fehlerfortpflanzung inkl. Nebendiagonal-Kovarianz für Nullstelle x_root = -b / m:
    //    dg/dm = b / m^2, dg/db = -1 / m
    let m = res.params()[0];
    let b = res.params()[1];
    let (x_root, x_root_err) = res
        .propagate(&stats, |p| -p[1] / p[0])
        .expect("propagated x-intercept");
    let g_m = b / (m * m);
    let g_b = -1.0 / m;
    let expected_root_var = g_m * g_m * c[(0, 0)] + 2.0 * g_m * g_b * c[(0, 1)] + g_b * g_b * c[(1, 1)];
    assert!((x_root - (-b / m)).abs() < 1e-14);
    assert!((x_root_err - expected_root_var.sqrt()).abs() < 1e-9);
    Ok(())
}

#[test]
fn relative_weighted_is_scale_invariant_and_pulls_match_chi_squared() -> Result<(), FitError> {
    let x = vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
    let y = DVector::from_vec(vec![1.1, 2.9, 5.2, 6.8, 9.1, 10.9]);
    let base_weights = DVector::from_vec(vec![1.0, 1.0, 2.0, 2.0, 0.5, 0.5]);
    let scaled_weights = &base_weights * 37.5; // Beliebiger unbekannter Skalenfaktor

    let p1 = GenericFitProblem::new(LinearModel, x.clone(), y.clone(), [1.0, 0.0])?
        .with_relative_uncertainties(&base_weights)?;
    let p2 = GenericFitProblem::new(LinearModel, x, y, [1.0, 0.0])?
        .with_relative_uncertainties(&scaled_weights)?;

    let (res1, rep1) = LevenbergMarquardt::new().with_xtol(1e-12).minimize(p1);
    let (res2, rep2) = LevenbergMarquardt::new().with_xtol(1e-12).minimize(p2);
    assert!(rep1.termination.was_successful());
    assert!(rep2.termination.was_successful());

    let stats1 = res1.fit_statistics()?;
    let stats2 = res2.fit_statistics()?;

    // Parameter UND geschätzte Kovarianzmatrix sind bei relativen Gewichten skaleninvariant!
    for j in 0..2 {
        assert!((res1.params()[j] - res2.params()[j]).abs() < 1e-11);
        assert!((stats1.std_errors[j] - stats2.std_errors[j]).abs() < 1e-11);
    }

    let pulls = res1.pulls().expect("finite pulls");
    assert!((pulls.norm_squared() - stats1.chi_squared()).abs() < 1e-11);

    let raw_res = res1.unweighted_residuals().expect("finite residuals");
    assert_eq!(raw_res.len(), 6);
    assert!((pulls[4] - raw_res[4] / base_weights[4]).abs() < 1e-12);
    Ok(())
}

#[test]
fn parameter_bounds_and_fixed_parameters_enforce_physical_constraints() -> Result<(), FitError> {
    // Daten aus y = 2.0 * x - 0.8 -> unbeschränkter Fit liefert negativen Achsenabschnitt b ≈ -0.8.
    // Mit Schranke b >= 0.0 muss b am physikalischen Rand 0.0 landen.
    let x = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let y: Vec<f64> = x.iter().map(|&xi| 2.0 * xi - 0.8).collect();

    let bounded = GenericFitProblem::new(LinearModel, x.clone(), DVector::from_vec(y.clone()), [1.0, 0.0])?
        .with_bounds([ParamBound::Lower(0.0), ParamBound::Lower(0.0)])?;
    let (res, rep) = LevenbergMarquardt::new().with_xtol(1e-12).minimize(bounded);
    assert!(rep.termination.was_successful());
    assert!(res.params()[1] >= 0.0);
    assert!(res.params()[1] < 1e-6, "expected b ≈ 0, got {}", res.params()[1]);
    // Beste Gerade durch den Ursprung: m = sum(x*y) / sum(x^2) = (1.2 + 6.4 + 15.6 + 28.8 + 46.0) / 55 = 98 / 55
    assert!((res.params()[0] - (98.0 / 55.0)).abs() < 1e-6);

    // Domänensensitives Modell mit sqrt(p[0]) und Startwert exakt auf der Grenze p[0] = 0.0:
    // Weder Solver-Schritte noch numerische Finite Differenzen dürfen p[0] < 0 auswerten.
    let sqrt_x = vec![1.0, 2.0, 3.0, 4.0];
    let sqrt_y = DVector::from_vec(vec![4.0, 7.0, 10.0, 13.0]); // sqrt(9) * x + 1 = 3*x + 1
    let sigma = DVector::from_element(4, 0.1);
    let sqrt_prob =
        GenericFitProblem::from_fn(sqrt_x, sqrt_y, [0.0, 0.5], |&xi, p| p[0].sqrt() * xi + p[1])?
            .with_bounds([ParamBound::Lower(0.0), ParamBound::Interval(-5.0, 5.0)])?
            .with_uncertainties(&sigma)?;

    let (sqrt_res, sqrt_rep) = LevenbergMarquardt::new().with_xtol(1e-12).minimize(sqrt_prob);
    assert!(sqrt_rep.termination.was_successful());
    assert!((sqrt_res.params()[0] - 9.0).abs() < 1e-5);
    assert!((sqrt_res.params()[1] - 1.0).abs() < 1e-5);

    // Fehlerweitergabe von BoundError in FitError via `?`
    let bad_bound: Result<_, FitError> = (|| {
        let p = GenericFitProblem::new(LinearModel, x, DVector::from_vec(y), [1.0, -2.0])?
            .with_bounds([ParamBound::Free, ParamBound::Lower(0.0)])?;
        Ok(p)
    })();
    assert_eq!(
        bad_bound.err(),
        Some(FitError::Bound(BoundError::InitialGuessOutOfBounds {
            index: 1
        }))
    );
    Ok(())
}

#[test]
fn fn_model_and_brent_find_level_and_fwhm_on_gaussian_peak() -> Result<(), FitError> {
    let amp = 5.0_f64;
    let mu = 1.38_f64;
    let sigma = 0.06_f64;
    let bg = 0.45_f64;

    let x_vals: Vec<f64> = (0..80).map(|i| 1.0 + i as f64 * 0.01).collect();
    let y_vals: Vec<f64> = x_vals
        .iter()
        .map(|&x| amp * (-0.5 * ((x - mu) / sigma).powi(2)).exp() + bg)
        .collect();

    let problem = GenericFitProblem::from_fn(
        x_vals,
        DVector::from_vec(y_vals),
        [3.0, 1.35, 0.1, 0.0],
        |&x, p| p[0] * (-0.5 * ((x - p[1]) / p[2]).powi(2)).exp() + p[3],
    )?
    .with_bounds([
        ParamBound::Lower(0.0),
        ParamBound::Interval(1.1, 1.7),
        ParamBound::Lower(1e-4),
        ParamBound::FixedAt(bg),
    ])?;

    let (result, report) = LevenbergMarquardt::new().with_xtol(1e-12).minimize(problem);
    assert!(report.termination.was_successful());

    let stats = result.fit_statistics()?;
    assert_eq!(stats.dof, 80 - 3); // 1 Parameter (bg) fixiert -> 3 freie Parameter
    assert_eq!(stats.std_errors[3], 0.0);

    // Exakte Gauß-FWHM: 2 * sqrt(2 * ln(2)) * sigma
    let fwhm = result
        .find_fwhm(1.0, 1.79, 80, bg)
        .expect("Gaussian peak FWHM");
    let expected_fwhm = 2.0 * (2.0 * std::f64::consts::LN_2).sqrt() * sigma;
    assert!((fwhm.width - expected_fwhm).abs() < 1e-7);
    assert!((fwhm.peak_x - mu).abs() < 1e-7);

    // Beide Schnittpunkte auf halber Höhe auch per find_all_levels prüfen
    let crossings = result.find_all_levels(fwhm.half_max, 1.0, 1.79, 80);
    assert_eq!(crossings.len(), 2);
    assert!((crossings[0] - fwhm.x_left).abs() < 1e-11);
    assert!((crossings[1] - fwhm.x_right).abs() < 1e-11);
    assert!((result.find_level(fwhm.half_max, 1.0, 1.79, 80).unwrap() - fwhm.x_left).abs() < 1e-11);
    Ok(())
}
