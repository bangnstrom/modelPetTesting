use axum::{extract::{DefaultBodyLimit, Multipart, State}, http::StatusCode, response::{Html, IntoResponse}, routing::{get, post}, Json, Router};
use base64::{engine::general_purpose::STANDARD, Engine};
use image::{ImageFormat, ImageReader, Limits};
use serde::{Deserialize, Serialize};
use std::{io::Cursor, path::PathBuf, sync::Arc, time::Duration};
use tokio::{process::Command, sync::Semaphore};

const MAX_BYTES: usize = 10 * 1024 * 1024;
const MAX_PIXELS: u64 = 20_000_000;
#[derive(Clone)]
struct App { pet: PathBuf, python: PathBuf, weights: PathBuf, max_side: u32, slots: Arc<Semaphore> }
#[derive(Deserialize)]
struct Prediction { count: usize, points_xy: Vec<[f64; 2]> }
#[derive(Serialize)]
struct ResultBody { count: usize, points_xy: Vec<[f64; 2]>, image_png: String }

type ApiError = (StatusCode, String);
fn bad(message: &str) -> ApiError { (StatusCode::BAD_REQUEST, message.to_owned()) }
fn internal(message: &str) -> ApiError { (StatusCode::INTERNAL_SERVER_ERROR, message.to_owned()) }

fn normalize_image(bytes: &[u8]) -> Result<Vec<u8>, ApiError> {
    if bytes.len() > MAX_BYTES { return Err(bad("Image exceeds the 10 MB limit.")); }
    let format = image::guess_format(bytes).map_err(|_| bad("Please upload a JPEG or PNG image."))?;
    if format != ImageFormat::Jpeg && format != ImageFormat::Png { return Err(bad("Please upload a JPEG or PNG image.")); }
    let reader = ImageReader::with_format(Cursor::new(bytes), format);
    let (w, h) = reader.into_dimensions().map_err(|_| bad("Could not read image dimensions."))?;
    if w < 32 || h < 32 || u64::from(w) * u64::from(h) > MAX_PIXELS { return Err(bad("Image must be at least 32 × 32 and at most 20 megapixels.")); }
    let mut reader = ImageReader::with_format(Cursor::new(bytes), format);
    let mut limits = Limits::default();
    limits.max_image_width = Some(20_000); limits.max_image_height = Some(20_000); limits.max_alloc = Some(160_000_000);
    reader.limits(limits);
    let image = reader.decode().map_err(|_| bad("Could not decode image."))?.to_rgb8();
    let mut png = Cursor::new(Vec::new());
    image.write_to(&mut png, ImageFormat::Png).map_err(|_| internal("Could not prepare image."))?;
    Ok(png.into_inner())
}

async fn infer(State(app): State<App>, mut form: Multipart) -> Result<Json<ResultBody>, ApiError> {
    let mut data = None;
    while let Some(field) = form.next_field().await.map_err(|_| bad("Invalid upload."))? {
        if field.name() == Some("image") {
            if data.is_some() { return Err(bad("Upload exactly one image.")); }
            data = Some(field.bytes().await.map_err(|_| bad("Image is too large or invalid."))?);
        }
    }
    let data = data.ok_or_else(|| bad("Choose an image first."))?;
    let png = tokio::task::spawn_blocking(move || normalize_image(&data)).await.map_err(|_| internal("Image processing failed."))??;
    let _permit = app.slots.try_acquire().map_err(|_| (StatusCode::TOO_MANY_REQUESTS, "The model is busy. Please try again shortly.".to_owned()))?;
    let dir = tempfile::tempdir().map_err(|_| internal("Could not create temporary files."))?;
    let input = dir.path().join("input.png"); let output = dir.path().join("prediction.json");
    std::fs::write(&input, &png).map_err(|_| internal("Could not save temporary image."))?;
    let mut command = Command::new(&app.python);
    command.current_dir(&app.pet).arg("test.py").arg("--image_path").arg(&input).arg("--resume").arg(&app.weights).args(["--device", "cpu", "--upper_bound"]).arg(app.max_side.to_string()).arg("--output_json").arg(&output).kill_on_drop(true);
    let result = tokio::time::timeout(Duration::from_secs(300), command.output()).await.map_err(|_| (StatusCode::GATEWAY_TIMEOUT, "Inference timed out.".to_owned()))?.map_err(|e| { eprintln!("Could not start inference: {e}"); internal("Could not start inference. Check server setup.") })?;
    if !result.status.success() { eprintln!("Inference failed: {}", String::from_utf8_lossy(&result.stderr)); return Err(internal("Model inference failed. Check the server logs and setup.")); }
    let prediction: Prediction = serde_json::from_slice(&std::fs::read(output).map_err(|_| internal("Model did not produce a result."))?).map_err(|_| internal("Model returned an invalid result."))?;
    if prediction.count != prediction.points_xy.len() || prediction.points_xy.iter().flatten().any(|v| !v.is_finite()) { return Err(internal("Model returned invalid points.")); }
    Ok(Json(ResultBody { count: prediction.count, points_xy: prediction.points_xy, image_png: STANDARD.encode(png) }))
}

async fn index() -> impl IntoResponse { Html(include_str!("../web/index.html")) }
#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = std::env::current_dir()?;
    let pet = std::env::var_os("PET_DIR").map(PathBuf::from).unwrap_or(root.join("runtime/PET"));
    let pet = std::fs::canonicalize(pet)?;
    let python = std::env::var_os("PET_PYTHON").map(PathBuf::from).unwrap_or(root.join("runtime/venv/bin/python"));
    let weights = std::env::var_os("PET_WEIGHTS").map(PathBuf::from).unwrap_or(root.join("runtime/PET_Finetuned.safetensors"));
    let python = std::fs::canonicalize(python)?; let weights = std::fs::canonicalize(weights)?;
    let max_side: u32 = std::env::var("MAX_SIDE").unwrap_or_else(|_| "1024".into()).parse()?;
    if !(128..=2560).contains(&max_side) { return Err("MAX_SIDE must be between 128 and 2560".into()); }
    let app = App { pet, python, weights, max_side, slots: Arc::new(Semaphore::new(1)) };
    let router = Router::new().route("/", get(index)).route("/api/infer", post(infer)).layer(DefaultBodyLimit::max(MAX_BYTES + 64 * 1024)).with_state(app);
    let address = std::env::var("BIND").unwrap_or_else(|_| "127.0.0.1:3000".into());
    let listener = tokio::net::TcpListener::bind(&address).await?;
    eprintln!("Listening on http://{address} (CPU, max side {max_side}px)");
    axum::serve(listener, router).await?; Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn rejects_invalid_and_small_images() {
        assert!(normalize_image(b"not an image").is_err());
        let mut buf = Cursor::new(Vec::new());
        image::RgbImage::new(8, 8).write_to(&mut buf, ImageFormat::Png).unwrap();
        assert!(normalize_image(buf.get_ref()).is_err());
    }
    #[test] fn accepts_png_and_returns_png() {
        let mut buf = Cursor::new(Vec::new());
        image::RgbImage::new(32, 32).write_to(&mut buf, ImageFormat::Png).unwrap();
        let result = normalize_image(buf.get_ref()).unwrap();
        assert_eq!(image::guess_format(&result).unwrap(), ImageFormat::Png);
    }
}
