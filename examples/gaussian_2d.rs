//! Example 5: 2D-Gaussian-Surface-Fit (gewichtet / WLS mit analytischer Jacobi-Matrix).
//!
//! Demonstriert 2D-Fitting (`X = (f64, f64)`) an einer rotierten, anisotropen
//! 2D-Gaußverteilung (z. B. elliptisches Laserstrahlprofil / PSF auf einem Sensor)
//! mit 7 Parametern `[A, x0, y0, sigma_x, sigma_y, theta, offset]`.
//!
//! Visualisiert das Ergebnis als 2×2-`MultiChart` mit `cartesius`:
//! 1. Interaktiver 3D-Plot (`Chart3D`): Messpunkte (farbcodiert) + gefittetes Oberflächen-Gitter
//! 2. 2D-Heatmap (`RawImage`): Verrauschte 2D-Messdaten
//! 3. 2D-Heatmap (`RawImage`): Gefittetes Modell mit 1σ/2σ/3σ-Konturellipsen & Hauptachsen
//! 4. 1D-Querschnitte (`SingleChart`): X- und Y-Schnitte durch das Peak-Zentrum `(x0, y0)` mit ±1σ-Fehlerbalken
//!
//! Ausführen mit: `cargo run --example gaussian_2d`

use cartesius::{
    Chart3D, ChartTheme, GridItem, MultiChart, Point3D, PointData, RawImage, Series, Series3D,
    SeriesStyle, SingleChart,
};
use chifit::nalgebra::{DVector, SVector};
use chifit::{FitModel, GenericFitProblem, LevenbergMarquardt};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

/// 7-Parameter-Modell einer rotierten, anisotropen 2D-Gaußverteilung mit Offset:
/// `z(x, y) = A * exp(-0.5 * ((u / sigma_x)^2 + (v / sigma_y)^2)) + offset`
/// mit gedrehten Koordinaten `(u, v)` um das Zentrum `(x0, y0)` und Winkel `theta`.
///
/// Parameter: `[A, x0, y0, sigma_x, sigma_y, theta, offset]`
struct Gaussian2DModel;

impl FitModel<(f64, f64), 7> for Gaussian2DModel {
    fn eval(&self, &(x, y): &(f64, f64), p: &SVector<f64, 7>) -> f64 {
        let (amp, x0, y0, sx, sy, theta, offset) = (p[0], p[1], p[2], p[3], p[4], p[5], p[6]);
        let (sin_t, cos_t) = theta.sin_cos();
        let dx = x - x0;
        let dy = y - y0;
        let u = dx * cos_t + dy * sin_t;
        let v = -dx * sin_t + dy * cos_t;

        let exponent = -0.5 * ((u / sx).powi(2) + (v / sy).powi(2));
        amp * exponent.exp() + offset
    }

    /// Analytische Jacobi-Zeile für schnelle, hochpräzise Konvergenz.
    fn jacobian_row(&self, &(x, y): &(f64, f64), p: &SVector<f64, 7>) -> Option<[f64; 7]> {
        let (amp, x0, y0, sx, sy, theta) = (p[0], p[1], p[2], p[3], p[4], p[5]);
        if sx.abs() < f64::EPSILON || sy.abs() < f64::EPSILON {
            return None;
        }

        let (sin_t, cos_t) = theta.sin_cos();
        let dx = x - x0;
        let dy = y - y0;
        let u = dx * cos_t + dy * sin_t;
        let v = -dx * sin_t + dy * cos_t;

        let inv_sx2 = 1.0 / (sx * sx);
        let inv_sy2 = 1.0 / (sy * sy);
        let g = (-0.5 * (u * u * inv_sx2 + v * v * inv_sy2)).exp();
        let ag = amp * g;

        let qu = u * inv_sx2;
        let qv = v * inv_sy2;

        Some([
            g,                                      // dz / dA
            ag * (qu * cos_t - qv * sin_t),         // dz / dx0
            ag * (qu * sin_t + qv * cos_t),         // dz / dy0
            ag * (u * u) / (sx * sx * sx),          // dz / dsigma_x
            ag * (v * v) / (sy * sy * sy),          // dz / dsigma_y
            ag * u * v * (inv_sy2 - inv_sx2),       // dz / dtheta
            1.0,                                    // dz / doffset
        ])
    }
}

/// Erzeugt eine standardnormalverteilte Zufallszahl via Box-Muller-Transformation.
fn sample_standard_normal(rng: &mut StdRng) -> f64 {
    let u1 = rng.gen_range(1e-12_f64..1.0_f64);
    let u2 = rng.gen_range(0.0_f64..1.0_f64);
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

/// Perzeptuelle Inferno-ähnliche Colormap für Werte `t` in `[0.0, 1.0]`.
fn inferno_rgb(t: f64) -> [u8; 3] {
    const STOPS: [(f64, [f64; 3]); 7] = [
        (0.00, [10.0, 7.0, 32.0]),
        (0.18, [66.0, 10.0, 104.0]),
        (0.36, [147.0, 38.0, 103.0]),
        (0.54, [221.0, 81.0, 58.0]),
        (0.72, [249.0, 142.0, 9.0]),
        (0.88, [252.0, 210.0, 62.0]),
        (1.00, [252.0, 255.0, 164.0]),
    ];

    let clamped = t.clamp(0.0, 1.0);
    for w in STOPS.windows(2) {
        let (t0, c0) = w[0];
        let (t1, c1) = w[1];
        if clamped <= t1 {
            let alpha = (clamped - t0) / (t1 - t0);
            return [
                (c0[0] + alpha * (c1[0] - c0[0])).round() as u8,
                (c0[1] + alpha * (c1[1] - c0[1])).round() as u8,
                (c0[2] + alpha * (c1[2] - c0[2])).round() as u8,
            ];
        }
    }
    [252, 255, 164]
}

/// Rendert die gemessene 2D-Sensor-Matrix als hochskalierte RGB8-Heatmap (Y-Achse nach oben).
fn render_measured_heatmap(
    grid_n: usize,
    z_grid: &[f64],
    z_min: f64,
    z_max: f64,
    cell_px: usize,
) -> Result<RawImage, Box<dyn std::error::Error>> {
    let size = (grid_n * cell_px) as u32;
    let mut pixels = vec![0u8; (size as usize) * (size as usize) * 3];
    let inv_span = 1.0 / (z_max - z_min).max(1e-12);

    for py in 0..(size as usize) {
        // py = 0 liegt oben -> entspricht höchstem Y-Index
        let gy = grid_n - 1 - (py / cell_px);
        for px in 0..(size as usize) {
            let gx = px / cell_px;
            let val = z_grid[gy * grid_n + gx];
            let rgb = inferno_rgb((val - z_min) * inv_span);
            let idx = (py * (size as usize) + px) * 3;
            pixels[idx] = rgb[0];
            pixels[idx + 1] = rgb[1];
            pixels[idx + 2] = rgb[2];
        }
    }

    Ok(RawImage::try_new(
        "Measured 2D Intensity (Noisy Sensor)",
        size,
        size,
        pixels,
    )?)
}

/// Rendert das gefittete 2D-Modell als glatte Heatmap inklusive 1σ-, 2σ- und 3σ-Konturellipsen
/// sowie der Hauptachsen im Peak-Zentrum.
fn render_fitted_heatmap(
    params: &SVector<f64, 7>,
    coord_min: f64,
    coord_max: f64,
    z_min: f64,
    z_max: f64,
    img_size: usize,
) -> Result<RawImage, Box<dyn std::error::Error>> {
    let mut pixels = vec![0u8; img_size * img_size * 3];
    let inv_span = 1.0 / (z_max - z_min).max(1e-12);

    let (x0, y0, sx, sy, theta) = (params[1], params[2], params[3].abs(), params[4].abs(), params[5]);
    let (sin_t, cos_t) = theta.sin_cos();

    for py in 0..img_size {
        let fy = 1.0 - (py as f64) / ((img_size - 1) as f64);
        let y = coord_min + fy * (coord_max - coord_min);

        for px in 0..img_size {
            let fx = (px as f64) / ((img_size - 1) as f64);
            let x = coord_min + fx * (coord_max - coord_min);

            let z = Gaussian2DModel.eval(&(x, y), params);
            let mut rgb = inferno_rgb((z - z_min) * inv_span);

            // Transformierte Koordinaten für Konturellipsen & Hauptachsen
            let dx = x - x0;
            let dy = y - y0;
            let u = dx * cos_t + dy * sin_t;
            let v = -dx * sin_t + dy * cos_t;
            let r_mahal = ((u / sx).powi(2) + (v / sy).powi(2)).sqrt();

            // 1σ-, 2σ- und 3σ-Konturen zeichnen
            let on_contour = (r_mahal - 1.0).abs() < 0.035
                || (r_mahal - 2.0).abs() < 0.035
                || (r_mahal - 3.0).abs() < 0.035;

            // Hauptachsen innerhalb der 2σ-Ellipse
            let on_axes = r_mahal <= 2.0 && (u.abs() < 0.045 || v.abs() < 0.045);

            if on_contour {
                // Helles Cyan/Weiß für klaren Kontrast auf Inferno
                rgb = [235, 250, 255];
            } else if on_axes {
                // Halbtransparentes Weiß mit dem Hintergrund mischen
                rgb = [
                    ((rgb[0] as u16 + 255) / 2) as u8,
                    ((rgb[1] as u16 + 255) / 2) as u8,
                    ((rgb[2] as u16 + 255) / 2) as u8,
                ];
            }

            let idx = (py * img_size + px) * 3;
            pixels[idx] = rgb[0];
            pixels[idx + 1] = rgb[1];
            pixels[idx + 2] = rgb[2];
        }
    }

    Ok(RawImage::try_new(
        "Fitted 2D Gaussian + 1σ / 2σ / 3σ Contours",
        img_size as u32,
        img_size as u32,
        pixels,
    )?)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 1. Synthetische 2D-Sensordaten auf einem 25×25-Gitter in [-5, 5] × [-5, 5] erzeugen
    let grid_n = 25usize;
    let coord_min = -5.0_f64;
    let coord_max = 5.0_f64;
    let coords: Vec<f64> = (0..grid_n)
        .map(|i| coord_min + (coord_max - coord_min) * (i as f64) / ((grid_n - 1) as f64))
        .collect();

    let true_params = [120.0, 1.40, -0.85, 1.60, 0.75, 0.55, 8.50];
    let true_sv = SVector::from(true_params);
    let param_names = [
        "Amplitude (A)   ",
        "Center X (x0)   ",
        "Center Y (y0)   ",
        "Width X (σ_x)   ",
        "Width Y (σ_y)   ",
        "Angle θ (rad)   ",
        "Background (B)  ",
    ];

    let mut rng = StdRng::seed_from_u64(42);
    let mut xy_data = Vec::with_capacity(grid_n * grid_n);
    let mut z_vals = Vec::with_capacity(grid_n * grid_n);
    let mut sigma_z = Vec::with_capacity(grid_n * grid_n);

    for &y in &coords {
        for &x in &coords {
            let exact = Gaussian2DModel.eval(&(x, y), &true_sv);
            // Realistisches Poisson- + Ausleserauschen (σ_read = 2.0)
            let err = (exact.max(1.0) + 4.0).sqrt();
            let noisy = exact + err * sample_standard_normal(&mut rng);
            xy_data.push((x, y));
            z_vals.push(noisy);
            sigma_z.push(err);
        }
    }

    // 2. Gewichtetes 2D-Fit-Problem (WLS) mit bewussten Startabweichungen lösen
    let initial_guess = [90.0, 0.5, 0.0, 1.1, 1.1, 0.1, 5.0];
    let problem = GenericFitProblem::new(
        Gaussian2DModel,
        xy_data,
        DVector::from_vec(z_vals.clone()),
        initial_guess,
    )?
    .with_uncertainties(&DVector::from_vec(sigma_z.clone()))?;

    let (result, report) = LevenbergMarquardt::new()
        .with_xtol(1e-10)
        .with_patience(100)
        .minimize(problem);

    if !report.termination.was_successful() {
        return Err(format!("LM-Optimierung fehlgeschlagen: {:?}", report.termination).into());
    }

    // 3. Ergebnisse & 1-Sigma-Standardfehler ausgeben
    println!("--- 2D Rotated Gaussian Fit (Weighted Least Squares) ---");
    println!(
        "Datenpunkte: {} ({}×{}), Auswertungen: {}\n",
        grid_n * grid_n,
        grid_n,
        grid_n,
        report.number_of_evaluations
    );

    let stats = result.fit_statistics()?;
    println!(
        "Reduziertes Chi^2: {:.4} (dof = {})\n",
        stats.reduced_chi_squared, stats.dof
    );
    for i in 0..7 {
        println!(
            "{}: {:8.4} ± {:.4}  (Erwartet: {:7.4})",
            param_names[i],
            result.params()[i],
            stats.std_errors[i],
            true_params[i]
        );
    }
    println!(
        "\nRotationswinkel: {:.2}° (Erwartet: {:.2}°)",
        result.params()[5].to_degrees(),
        true_params[5].to_degrees()
    );

    // 4. Gemeinsame Farbskala für 3D-Plot & Heatmaps berechnen
    let z_min = z_vals.iter().copied().fold(f64::INFINITY, f64::min);
    let z_max = z_vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let inv_span = 1.0 / (z_max - z_min).max(1e-12);

    // --- Kachel 1: Interaktiver 3D-Plot (Messpunkte + gefittetes Oberflächen-Gitter) ---
    let mut series_3d = Vec::new();

    // Oberflächen-Gitterlinien entlang X und Y (15×15 Linien für klares 3D-Wireframe)
    let wire_n = 15usize;
    let wire_samples = 45usize;
    for i in 0..wire_n {
        let fixed = coord_min + (coord_max - coord_min) * (i as f64) / ((wire_n - 1) as f64);

        let line_x = Series3D::new(
            if i == 0 { "Fitted Surface" } else { "" },
            SeriesStyle::Line {
                width: 1,
                color: Some([70, 150, 220]),
            },
        )
        .with_points((0..wire_samples).map(|j| {
            let x = coord_min + (coord_max - coord_min) * (j as f64) / ((wire_samples - 1) as f64);
            let intensity = result.predict(&(x, fixed));
            // In `plotters`/`cartesius` zeigt die 2. Achse (Y) vertikal nach oben.
            Point3D::new(x as f32, intensity as f32, fixed as f32)
        }));

        let line_y = Series3D::new(
            "",
            SeriesStyle::Line {
                width: 1,
                color: Some([70, 150, 220]),
            },
        )
        .with_points((0..wire_samples).map(|j| {
            let y = coord_min + (coord_max - coord_min) * (j as f64) / ((wire_samples - 1) as f64);
            let intensity = result.predict(&(fixed, y));
            Point3D::new(fixed as f32, intensity as f32, y as f32)
        }));

        series_3d.push(line_x);
        series_3d.push(line_y);
    }

    // Messpunkte farbcodiert nach Intensität
    let measured_3d = Series3D::new(
        "Measured Data",
        SeriesStyle::Scatter {
            radius: 3,
            filled: true,
            color: Some([249, 142, 9]),
        },
    )
    .with_points(result.x().iter().zip(result.y().iter()).map(|(&(x, y), &z)| {
        let [r, g, b] = inferno_rgb((z - z_min) * inv_span);
        Point3D::new(x as f32, z as f32, y as f32)
            .with_radius(3)
            .with_color(r, g, b)
    }));
    series_3d.push(measured_3d);

    let chart_3d = Chart3D::new("Interactive 3D Surface Fit")
        .series(series_3d)
        .labels("X", "Intensity", "Y")
        .view_orientation(0.42, 0.48)
        .with_scale(0.62);

    // --- Kachel 2 & 3: 2D-Heatmaps (Messdaten & gefittetes Modell mit Konturen) ---
    let measured_img = render_measured_heatmap(grid_n, &z_vals, z_min, z_max, 10)?;
    let fitted_img =
        render_fitted_heatmap(result.params(), coord_min, coord_max, z_min, z_max, 250)?;

    // --- Kachel 4: 1D-Querschnitte durch das gefittete Peak-Zentrum (x0, y0) ---
    let x0 = result.params()[1];
    let y0 = result.params()[2];

    // Nächstliegende Gitterzeile (y ≈ y0) und Gitterspalte (x ≈ x0) finden
    let nearest_row = coords
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| (*a - y0).abs().total_cmp(&(*b - y0).abs()))
        .map(|(idx, _)| idx)
        .unwrap_or(grid_n / 2);
    let nearest_col = coords
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| (*a - x0).abs().total_cmp(&(*b - x0).abs()))
        .map(|(idx, _)| idx)
        .unwrap_or(grid_n / 2);

    let y_slice_val = coords[nearest_row];
    let x_slice_val = coords[nearest_col];

    let x_slice_data = Series::new(
        format!("X-Slice (y = {y_slice_val:.2} mm)"),
        SeriesStyle::Scatter {
            radius: 3,
            filled: true,
            color: Some([30, 136, 229]),
        },
    )
    .with_points((0..grid_n).map(|gx| {
        let idx = nearest_row * grid_n + gx;
        PointData::new(coords[gx] as f32, z_vals[idx] as f32)
            .with_y_err(sigma_z[idx] as f32)
            .with_color(30, 136, 229)
    }));

    let x_slice_fit = Series::new(
        "X-Slice Fit",
        SeriesStyle::Line {
            width: 2,
            color: Some([13, 71, 161]),
        },
    )
    .with_points((0..200).map(|i| {
        let x = coord_min + (coord_max - coord_min) * (i as f64) / 199.0;
        PointData::new(x as f32, result.predict(&(x, y_slice_val)) as f32)
    }));

    let y_slice_data = Series::new(
        format!("Y-Slice (x = {x_slice_val:.2} mm)"),
        SeriesStyle::Scatter {
            radius: 3,
            filled: true,
            color: Some([229, 57, 53]),
        },
    )
    .with_points((0..grid_n).map(|gy| {
        let idx = gy * grid_n + nearest_col;
        PointData::new(coords[gy] as f32, z_vals[idx] as f32)
            .with_y_err(sigma_z[idx] as f32)
            .with_color(229, 57, 53)
    }));

    let y_slice_fit = Series::new(
        "Y-Slice Fit",
        SeriesStyle::Line {
            width: 2,
            color: Some([183, 28, 28]),
        },
    )
    .with_points((0..200).map(|i| {
        let y = coord_min + (coord_max - coord_min) * (i as f64) / 199.0;
        PointData::new(y as f32, result.predict(&(x_slice_val, y)) as f32)
    }));

    let slice_chart = SingleChart::new("1D Cross-Sections Through Fitted Peak (±1σ)")
        .series(vec![x_slice_data, x_slice_fit, y_slice_data, y_slice_fit])
        .x_label("Coordinate x or y (mm)")
        .y_label("Intensity")
        .with_y_label_area_size(64);

    let grid = MultiChart::new(vec![
        GridItem::from(chart_3d),
        GridItem::from(measured_img),
        GridItem::from(fitted_img),
        GridItem::from(slice_chart),
    ])
    .with_theme(ChartTheme::light());

    let _ = cartesius::run_static("2D Rotated Gaussian Surface Fit", grid);
    Ok(())
}
