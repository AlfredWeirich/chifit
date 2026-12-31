//! Example 6: Optische Resonanzspektroskopie mit Parameter-Bounds, Fixierung,
//! relativen Gewichten (`RelativeWeighted`), `FnModel`-Closure, FWHM & ±2σ-Konfidenzband.
//!
//! Demonstriert die neuen `v0.4.0`-Funktionen im Zusammenspiel:
//! 1. **Closure-Modell (`GenericFitProblem::from_fn`)**: Lorentz-Resonanzpeak auf
//!    kalibriertem Untergrund ohne Boilerplate-`struct`.
//! 2. **Stack-allokierte `[ParamBound; 5]`**: Nicht-Negativität (`Lower`), spektrales
//!    Suchfenster (`Interval`) sowie ein aus einer Dunkelmessung fixierter Offset (`FixedAt`).
//! 3. **Relative Gewichtung (`with_relative_uncertainties`)**: Heteroskedastisches
//!    Detektorrauschen mit unbekanntem absolutem Verstärkungsfaktor.
//! 4. **1D-Brent-Analyse & Fehlerfortpflanzung**: Peak-Zentrum, **FWHM** (`find_fwhm`),
//!    Schwellenwert-Durchgänge (`find_all_levels`), Gütefaktor `Q = λ0 / FWHM` inkl.
//!    voller Kovarianz-Fortpflanzung (`result.propagate`), Korrelationsmatrix,
//!    ±2σ-Konfidenzband (`predict_with_uncertainty`) und Pull-Residuen (`result.pulls()`).
//!
//! Ausführen mit: `cargo run --example spectroscopy_bounds_fwhm`

use cartesius::{ChartTheme, GridItem, MultiChart, PointData, Series, SeriesStyle, SingleChart};
use chifit::nalgebra::{DVector, SVector};
use chifit::{GenericFitProblem, LevenbergMarquardt, ParamBound};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

/// Standardnormalverteilte Zufallszahl via Box-Muller-Transformation.
fn sample_normal(rng: &mut StdRng) -> f64 {
    let u1 = rng.gen_range(1e-12_f64..1.0_f64);
    let u2 = rng.gen_range(0.0_f64..1.0_f64);
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // --------------------------------------------------------
    // 1. Synthetisches Lorentz-Resonanzspektrum (510 nm bis 570 nm)
    // --------------------------------------------------------
    // Modell: I(λ) = A / (1 + ((λ - λ0) / γ)^2) + m * (λ - 540) + B_dark
    // Parameter: [A, λ0, γ, m, B_dark]
    let true_params = [42.0, 538.4, 3.2, -0.08, 4.50];
    let true_sv = SVector::from(true_params);
    let calibrated_dark_offset = 4.50;

    let lorentz_eval = |lam: &f64, p: &SVector<f64, 5>| {
        let (amp, lam0, gamma, slope, dark) = (p[0], p[1], p[2], p[3], p[4]);
        amp / (1.0 + ((*lam - lam0) / gamma).powi(2)) + slope * (*lam - 540.0) + dark
    };

    let mut rng = StdRng::seed_from_u64(2026);
    let num_points = 90;
    let wavelengths: Vec<f64> = (0..num_points)
        .map(|i| 510.0 + (i as f64 / (num_points - 1) as f64) * 60.0)
        .collect();

    // Wir kennen nur das relative Fehlerprofil (Signal + Basisrauschen), nicht aber den
    // absoluten ADC-Skalierungsfaktor `gain_noise_scale = 1.65`:
    let gain_noise_scale = 1.65;
    let mut intensities = Vec::with_capacity(num_points);
    let mut relative_weights = Vec::with_capacity(num_points);

    for &lam in &wavelengths {
        let exact = lorentz_eval(&lam, &true_sv);
        let rel_sigma = (0.4 + 0.05 * exact.max(0.0)).sqrt();
        let true_sigma = gain_noise_scale * rel_sigma;
        intensities.push(exact + true_sigma * sample_normal(&mut rng));
        relative_weights.push(rel_sigma);
    }

    // --------------------------------------------------------
    // 2. Gebundenes, relativ gewichtetes Closure-Problem aufbauen
    // --------------------------------------------------------
    let problem = GenericFitProblem::from_fn(
        wavelengths,
        DVector::from_vec(intensities),
        [25.0, 545.0, 6.0, 0.0, 0.0], // grobe Startschätzung
        lorentz_eval,
    )?
    .with_relative_uncertainties(&DVector::from_vec(relative_weights))?
    .with_bounds([
        ParamBound::Lower(0.0),                  // Amplitude A >= 0
        ParamBound::Interval(520.0, 560.0),      // Peak-Zentrum λ0 im Spektralfenster
        ParamBound::Interval(0.2, 25.0),         // Halbwerts-HWHM γ physikalisch begrenzt
        ParamBound::Interval(-2.0, 2.0),         // Lineare Drift m begrenzt
        ParamBound::FixedAt(calibrated_dark_offset), // Kalibrierter Dunkelstrom-Offset fixiert!
    ])?;

    let (result, report) = LevenbergMarquardt::new()
        .with_xtol(1e-11)
        .with_patience(150)
        .minimize(problem);

    if !report.termination.was_successful() {
        return Err(format!("LM-Optimierung fehlgeschlagen: {:?}", report.termination).into());
    }

    // --------------------------------------------------------
    // 3. Fit-Statistik, Korrelationsmatrix & Fehlerfortpflanzung
    // --------------------------------------------------------
    let stats = result.fit_statistics()?;
    let p = result.params();
    let names = [
        "Peak-Amplitude A ",
        "Zentrum λ0 (nm)  ",
        "HWHM γ (nm)      ",
        "Drift m (1/nm)   ",
        "Dunkel-Offset B  ",
    ];

    println!("--- Resonance Spectroscopy Fit (Bounds + Fixed + RelativeWeighted) ---");
    println!(
        "Auswertungen: {} | Geschätzter Varianzfaktor chi^2_red = {:.4} (dof = {}, Erwartet ≈ {:.4})\n",
        report.number_of_evaluations,
        stats.reduced_chi_squared,
        stats.dof,
        gain_noise_scale * gain_noise_scale
    );

    for i in 0..5 {
        let tag = if result.bounds()[i].is_fixed() {
            " [FIXIERT]"
        } else {
            ""
        };
        println!(
            "{}: {:8.4} ± {:.4}  (Erwartet: {:7.4}){}",
            names[i], p[i], stats.std_errors[i], true_params[i], tag
        );
    }

    let corr = stats.correlation();
    println!(
        "\nKorrelation R(A, γ) = {:+.3} (typische Peak-Höhe/Breite-Antikorrelation)",
        corr[(0, 2)]
    );

    // Abgeleiteter Resonator-Gütefaktor Q = λ0 / (2 * γ) und Peak-Fläche π * A * γ
    // inkl. voller Nebendiagonal-Kovarianz via `result.propagate`:
    if let Some((q_factor, q_err)) = result.propagate(&stats, |v| v[1] / (2.0 * v[2])) {
        let true_q = true_params[1] / (2.0 * true_params[2]);
        println!(
            "Gütefaktor Q = λ0 / FWHM : {:7.2} ± {:.2}  (Erwartet: {:.2})",
            q_factor, q_err, true_q
        );
    }
    if let Some((area, area_err)) =
        result.propagate(&stats, |v| std::f64::consts::PI * v[0] * v[2])
    {
        let true_area = std::f64::consts::PI * true_params[0] * true_params[2];
        println!(
            "Lorentz-Peakfläche π·A·γ : {:7.2} ± {:.2}  (Erwartet: {:.2})",
            area, area_err, true_area
        );
    }

    // --------------------------------------------------------
    // 4. 1D-Brent-Kurvenanalyse: FWHM & Schwellenwert-Durchgänge
    // --------------------------------------------------------
    let local_baseline = p[3] * (p[1] - 540.0) + p[4];
    let fwhm = result
        .find_fwhm(510.0, 570.0, 150, local_baseline)
        .ok_or("FWHM konnte nicht bestimmt werden")?;

    println!("\n--- 1D Brent Peak-Analyse ---");
    println!(
        "Peak-Maximum : λ = {:.4} nm (I = {:.3})",
        fwhm.peak_x, fwhm.peak_y
    );
    println!(
        "Numerische FWHM : {:.4} nm von [{:.4}, {:.4}] nm bei I_1/2 = {:.3} (2·γ = {:.4} nm)",
        fwhm.width,
        fwhm.x_left,
        fwhm.x_right,
        fwhm.half_max,
        2.0 * p[2]
    );

    let crossings_20 = result.find_all_levels(20.0, 510.0, 570.0, 150);
    if crossings_20.len() == 2 {
        println!(
            "Intensität >= 20.0 im Band : [{:.3} nm, {:.3} nm]",
            crossings_20[0], crossings_20[1]
        );
    }

    // --------------------------------------------------------
    // 5. Zweiteiliger Plot mit cartesius (Spektrum + ±2σ-Band + FWHM | Pull-Residuen)
    // --------------------------------------------------------
    let gain_est = stats.reduced_chi_squared.sqrt();
    let raw_series = Series::new(
        "Measured Spectrum",
        SeriesStyle::Scatter {
            radius: 3,
            filled: true,
            color: Some([110, 110, 110]),
        },
    )
    .with_points(
        result
            .x()
            .iter()
            .zip(result.y().iter())
            .zip(result.inv_sigmas().iter())
            .map(|((&lam, &y), &inv_w)| {
                let est_sigma = gain_est / inv_w;
                PointData::new(lam as f32, y as f32)
                    .with_y_err(est_sigma as f32)
                    .with_radius(3)
                    .with_color(110, 110, 110)
            }),
    );

    let mut fit_pts = Vec::with_capacity(300);
    let mut band_hi = Vec::with_capacity(300);
    let mut band_lo = Vec::with_capacity(300);
    for i in 0..300 {
        let lam = 510.0 + (i as f64 / 299.0) * 60.0;
        let (y_hat, sigma_hat) = result
            .predict_with_uncertainty(&lam, &stats)
            .unwrap_or((result.predict(&lam), 0.0));
        fit_pts.push(PointData::new(lam as f32, y_hat as f32));
        band_hi.push(PointData::new(lam as f32, (y_hat + 2.0 * sigma_hat) as f32));
        band_lo.push(PointData::new(lam as f32, (y_hat - 2.0 * sigma_hat) as f32));
    }

    let band_upper = Series::new(
        "+2σ Confidence Band",
        SeriesStyle::Line {
            width: 1,
            color: Some([120, 180, 245]),
        },
    )
    .with_points(band_hi);

    let band_lower = Series::new(
        "-2σ Confidence Band",
        SeriesStyle::Line {
            width: 1,
            color: Some([120, 180, 245]),
        },
    )
    .with_points(band_lo);

    let fit_series = Series::new(
        "Bounded Lorentz Fit",
        SeriesStyle::Line {
            width: 3,
            color: Some([15, 95, 215]),
        },
    )
    .with_points(fit_pts);

    let fwhm_series = Series::new(
        format!("FWHM = {:.2} nm", fwhm.width),
        SeriesStyle::Line {
            width: 3,
            color: Some([230, 85, 15]),
        },
    )
    .with_points(vec![
        PointData::new(fwhm.x_left as f32, fwhm.half_max as f32),
        PointData::new(fwhm.x_right as f32, fwhm.half_max as f32),
    ]);

    let spectrum_chart = SingleChart::new("Lorentz Resonance Fit (Bounds, Fixed Offset, ±2σ Band & FWHM)")
        .series(vec![raw_series, band_upper, band_lower, fit_series, fwhm_series])
        .x_label("Wavelength λ (nm)")
        .y_label("Intensity (a.u.)")
        .try_with_x_range(508.0, 572.0)?;

    // Pull-Residuen normiert auf die geschätzte Gesamtstreuung `gain_est`
    let pulls = result.pulls().ok_or("Pulls konnten nicht berechnet werden")?;
    let pull_series = Series::new(
        "Normalized Pulls (r_i / s)",
        SeriesStyle::Scatter {
            radius: 3,
            filled: true,
            color: Some([30, 150, 100]),
        },
    )
    .with_points(result.x().iter().zip(pulls.iter()).map(|(&lam, &pull)| {
        let norm_pull = pull / gain_est;
        PointData::new(lam as f32, norm_pull as f32)
            .with_radius(3)
            .with_color(30, 150, 100)
    }));

    let zero_line = Series::new(
        "Zero Baseline",
        SeriesStyle::Line {
            width: 1,
            color: Some([140, 140, 140]),
        },
    )
    .with_points(vec![
        PointData::new(510.0, 0.0),
        PointData::new(570.0, 0.0),
    ]);

    let pull_chart = SingleChart::new("Normalized Pull Residuals")
        .series(vec![zero_line, pull_series])
        .x_label("Wavelength λ (nm)")
        .y_label("Pull (σ)")
        .try_with_x_range(508.0, 572.0)?;

    let grid = MultiChart::new(vec![
        GridItem::Chart(spectrum_chart),
        GridItem::Chart(pull_chart),
    ])
    .with_theme(ChartTheme::light())
    .with_x_space(100);

    let _ = cartesius::run_static("Resonance Spectroscopy Showcase (chifit v0.4)", grid);
    Ok(())
}
