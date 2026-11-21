use super::*;
use std::process::Stdio;
use tokio::{io::AsyncWriteExt, process::Command, sync::Semaphore};

const MAX_UPLOAD: usize = 20 * 1024 * 1024;
static ENCODERS: Semaphore = Semaphore::const_new(1);

pub(super) async fn encode(manager: &Manager, request: Request<Incoming>) -> Resp {
    let (_, bytes) = match server::read_body(manager, request).await {
        Ok(body) => body,
        Err(response) => return response,
    };
    if bytes.is_empty() || bytes.len() > MAX_UPLOAD {
        return Failure::invalid("Choose a PNG, JPEG or WebP up to 20 MiB.").respond(None);
    }
    let Ok(_permit) = ENCODERS.try_acquire() else {
        return Failure(
            StatusCode::TOO_MANY_REQUESTS,
            "busy",
            "Image encoding is busy. Try again shortly.".into(),
        )
        .respond(None);
    };
    match tokio::time::timeout(
        std::time::Duration::from_secs(360),
        encode_upload(
            crate::config::resolve_path(
                &manager.cfg().path,
                "experiments/image-inversion/encode_upload.py",
            ),
            bytes,
        ),
    )
    .await
    {
        Ok(Ok(value)) => server::json_resp(StatusCode::OK, &value),
        Ok(Err(error)) => {
            eprintln!("image inversion encoder: {error}");
            Failure::invalid(
                "Could not encode the photo. Use a readable PNG, JPEG or WebP under 40 megapixels.",
            )
            .respond(None)
        }
        Err(_) => Failure(
            StatusCode::GATEWAY_TIMEOUT,
            "timeout",
            "Image encoding timed out.".into(),
        )
        .respond(None),
    }
}

async fn encode_upload(
    script: PathBuf,
    upload: Bytes,
) -> Result<Value, Box<dyn std::error::Error + Send + Sync>> {
    // The experiment codec client talks only to the configured VAE providers.
    // Denoising requests use the normal manager routes and native workers.
    let mut child = Command::new("/code/ComfyUI/.venv/bin/python")
        .arg(script)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .kill_on_drop(true)
        .spawn()?;
    let mut stdin = child.stdin.take().expect("piped stdin");
    stdin.write_all(&upload).await?;
    drop(stdin);
    let output = child.wait_with_output().await?;
    if !output.status.success() {
        return Err(format!("codec client exited with {}", output.status).into());
    }
    Ok(serde_json::from_slice(&output.stdout)?)
}
