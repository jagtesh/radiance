const form = document.querySelector("form");
const status = document.querySelector("#message");
const results = document.querySelector("#results");
const key = document.querySelector("#key");
const keyLabel = document.querySelector("#key-label");
const tokenKey = "radiance-experiment-token";
key.value = sessionStorage.getItem(tokenKey) ?? "";
keyLabel.hidden = Boolean(key.value);

async function request(url, token, body, contentType) {
  const response = await fetch(url, {
    method: "POST",
    headers: {"Authorization": "Bearer " + token, "Content-Type": contentType},
    body,
  });
  const data = await response.json().catch(() => null);
  if (response.status === 401) keyLabel.hidden = false;
  if (!response.ok) throw new Error(data?.error?.message ?? `Request failed (HTTP ${response.status}).`);
  return data;
}

function show(source, title, filename) {
  const figure = document.createElement("figure");
  const image = document.createElement("img");
  const label = document.createElement("figcaption");
  const download = document.createElement("a");
  image.src = source;
  image.alt = title;
  label.textContent = title;
  download.href = source;
  download.download = filename;
  download.textContent = "Save PNG";
  figure.append(image, label, download);
  results.append(figure);
}

form.addEventListener("submit", async event => {
  event.preventDefault();
  const prompt = form.elements.caption.value.trim();
  const photo = form.elements.photo.files[0];
  const token = key.value.trim();
  if (!prompt || !photo || !token) {
    status.textContent = "Choose a photo and enter a caption and API key.";
    return;
  }
  if (photo.size > 20 * 1024 * 1024) {
    status.textContent = "Choose a photo up to 20 MiB.";
    return;
  }
  for (const control of form.elements) control.disabled = true;
  results.replaceChildren();
  try {
    status.textContent = "Encoding the photograph.";
    const encoded = await request("/v1/experiments/inversion/encode", token, photo, "application/octet-stream");
    sessionStorage.setItem(tokenKey, token);
    keyLabel.hidden = true;
    show(encoded.original, "Original input", "original.png");

    for (const [name, model, title, steps] of [
      ["krea", "krea2", "Krea 2 Turbo", 8],
      ["qwen", "qwen-image", "Qwen-Image-2.1", 25],
    ]) {
      status.textContent = `Reconstructing with ${title}.`;
      const config = {model, prompt, steps, size: "512x512", seed: 42, stages: [], n: 1, output_format: "png"};
      const flow = (direction, bf16_le) => request("/v1/images/generations", token,
        JSON.stringify({...config, experimental_flow: {direction, bf16_le}}), "application/json");
      const inversion = await flow("invert", encoded[name]);
      const replay = await flow("replay", inversion.experimental_flow.bf16_le);
      show("data:image/png;base64," + replay.data[0].b64_json, title, name + ".png");
    }
    status.textContent = "Reconstruction complete.";
  } catch (error) {
    status.textContent = error.message;
  } finally {
    for (const control of form.elements) control.disabled = false;
  }
});
