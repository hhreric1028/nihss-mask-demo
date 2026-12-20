const groups = [
  ["意識、視線與臉部", [
    ["1a", "意識程度", 3], ["1b", "意識問答", 2], ["1c", "意識指令", 2],
    ["2", "凝視", 2], ["3", "視野", 3], ["4", "臉部麻痺", 3],
  ]],
  ["肢體運動與協調", [
    ["5a", "左臂運動", 4, true], ["5b", "右臂運動", 4, true],
    ["6a", "左腿運動", 4, true], ["6b", "右腿運動", 4, true], ["7", "肢體共濟失調", 2, true],
  ]],
  ["感覺與語言", [
    ["8", "感覺", 2], ["9", "語言", 3], ["10", "構音障礙", 2, true], ["11", "忽略", 2],
  ]],
];

const ui = Object.fromEntries([
  "scores-form", "score-fields", "reset", "total", "run", "slices", "status",
  "background", "thumbnail", "mri-file", "upload", "download", "focus", "transparency",
  "description", "heat-key", "anatomy-key", "percent", "originals", "controls",
  "source-title", "scan-status",
].map((id) => [id, document.getElementById(id)]));
const resultPanel = document.querySelector(".result-panel");
const inputs = new Map();
const buttons = document.querySelectorAll("[data-layer]");
const descriptions = {
  anatomy: "藍色標出依 NIHSS 子項和神經解剖規則推得的候選範圍。",
  data: "依 NIHSS 分數模擬定位。顏色越紅，該位置的相對分數越高。",
  fusion: "結合神經解剖規則與模擬預測。顏色越紅，該位置的相對分數越高。",
};
let layer = "fusion";
let template;
let result;

for (const [title, items] of groups) {
  const group = document.createElement("fieldset");
  group.className = "score-group";
  const legend = document.createElement("legend");
  legend.textContent = title;
  group.append(legend);
  const fields = document.createElement("div");
  fields.className = "fields";
  for (const [code, title, max, untestable] of items) {
    const label = document.createElement("label");
    const codeTag = document.createElement("span");
    codeTag.className = "item-code";
    codeTag.textContent = code;
    label.append(codeTag, document.createTextNode(title));
    const select = document.createElement("select");
    select.name = code;
    select.id = `score-${code}`;
    for (let value = 0; value <= max; value++) select.add(new Option(String(value), String(value)));
    if (untestable) select.add(new Option("UN", "UN"));
    select.add(new Option("未填", ""));
    label.append(select);
    fields.append(label);
    inputs.set(code, select);
  }
  group.append(fields);
  ui["score-fields"].append(group);
}

function createFrame(view, container, label) {
  const frame = document.createElement("div");
  frame.className = "slice-frame";
  const canvas = document.createElement("canvas");
  canvas.setAttribute("role", "img");
  canvas.setAttribute("aria-label", view.name + label);
  frame.append(canvas);
  for (const side of view.sides) {
    const marker = document.createElement("span");
    marker.textContent = side;
    marker.className = "orientation";
    marker.setAttribute("aria-hidden", "true");
    frame.append(marker);
  }
  container.append(frame);
  return canvas;
}

const views = [
  { name: "軸位", axis: 2, widthAxis: 0, heightAxis: 1, sides: ["R", "L"] },
  { name: "冠狀位", axis: 1, widthAxis: 0, heightAxis: 2, sides: ["R", "L"] },
  { name: "矢狀位", axis: 0, widthAxis: 1, heightAxis: 2, sides: ["P", "A"] },
].map((view) => {
  const card = document.createElement("div");
  card.className = "slice";
  const original = createFrame(view, ui.originals, "原圖");
  const canvas = createFrame(view, ui.slices, "定位疊圖");
  const slider = document.createElement("input");
  slider.type = "range";
  slider.min = "0";
  slider.disabled = true;
  slider.setAttribute("aria-label", `${view.name}切片`);
  const caption = document.createElement("div");
  caption.className = "slice-caption";
  const name = document.createElement("span");
  name.textContent = view.name;
  const count = document.createElement("span");
  count.textContent = "—";
  caption.append(name, count);
  card.append(caption, slider);
  ui.controls.append(card);
  const state = { ...view, original, canvas, slider, count };
  slider.addEventListener("input", () => renderSlice(state));
  return state;
});

function decode(base64) {
  const raw = atob(base64);
  const bytes = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
  return bytes;
}

function renderSlice(view) {
  if (!template) return;
  const { shape } = template;
  const voxels = template[ui.background.value];
  const { axis, widthAxis, heightAxis, slider, count, original, canvas } = view;
  const [width, height] = [shape[widthAxis], shape[heightAxis]];
  const slice = Number(slider.value);
  original.width = canvas.width = width;
  original.height = canvas.height = height;
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(width, height);
  const source = ctx.createImageData(width, height);
  const coordinate = [0, 0, 0];
  coordinate[axis] = slice;
  const overlay = result?.[layer].voxels;
  const opacity = 1 - Number(ui.transparency.value) / 100;

  for (let row = 0; row < height; row++) {
    coordinate[heightAxis] = height - row - 1;
    for (let column = 0; column < width; column++) {
      coordinate[widthAxis] = column;
      const [x, y, z] = coordinate;
      const index = (x * shape[1] + y) * shape[2] + z;
      const gray = voxels[index];
      const brightness = gray ? gray : 12;
      const pixel = 4 * (row * width + column);
      const value = overlay?.[index] ?? 0;
      const heat = value / 255;
      const color = layer === "anatomy" ? [48, 169, 255] : [255, 235 - heat * 212, 66 - heat * 44];
      const alpha = opacity * (layer === "anatomy" ? value : Math.min(1, heat * 4));
      for (let channel = 0; channel < 3; channel++) {
        source.data[pixel + channel] = brightness;
        img.data[pixel + channel] = brightness * (1 - alpha) + color[channel] * alpha;
      }
      source.data[pixel + 3] = img.data[pixel + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  original.getContext("2d").putImageData(source, 0, 0);
  if (axis === 2) {
    ui.thumbnail.width = width;
    ui.thumbnail.height = height;
    ui.thumbnail.getContext("2d").putImageData(source, 0, 0);
  }
  count.textContent = `${slice + 1} / ${shape[axis]}`;
}

function renderSlices() {
  for (const view of views) renderSlice(view);
}

function setStatus(message, error = false) {
  ui.status.textContent = message;
  ui.status.classList.toggle("error", error);
}

function setResult(next) {
  result = next;
  ui.download.disabled = !result;
  renderSlices();
}

function formChanged() {
  const scores = [...inputs.values()].map((select) => select.value);
  ui.total.value = scores.reduce((sum, value) => sum + (Number(value) || 0), 0);
  if (result) {
    setResult(undefined);
    setStatus("分數已更新。請按「執行模擬」查看新結果。");
  }
}

async function fetchJson(url, options) {
  const response = await fetch(url, options);
  if (!response.headers.get("Content-Type")?.includes("application/json")) {
    throw new Error(`伺服器回應錯誤（${response.status}）。`);
  }
  const data = await response.json();
  if (!response.ok) throw new Error(data.error ?? "無法完成請求。");
  return data;
}

function chooseLayer(name) {
  layer = name;
  for (const button of buttons) {
    button.setAttribute("aria-pressed", String(button.dataset.layer === layer));
  }
  ui["heat-key"].hidden = layer === "anatomy";
  ui["anatomy-key"].hidden = layer !== "anatomy";
  ui.description.textContent = descriptions[layer];
  renderSlices();
}

function resetSlices() {
  for (const view of views) {
    view.slider.value = ui.background.value === "uploaded"
      ? Math.floor(template.shape[view.axis] / 2) : template.focus[view.axis];
  }
  renderSlices();
}

function updateBackground() {
  ui["source-title"].textContent = ui.background.value === "voxels" ? "標準腦圖" : "MRI 原圖";
  ui["scan-status"].classList.remove("error");
  ui["scan-status"].textContent = ui.background.value === "uploaded"
    ? template.uploadStatus : "支援 .nii 和 .nii.gz，影像只在本機處理。";
  renderSlices();
}

function setBusy(busy) {
  for (const id of ["run", "score-fields", "reset", "upload", "background"]) {
    ui[id].disabled = busy;
  }
  resultPanel.setAttribute("aria-busy", String(busy));
}

async function uploadMRI() {
  const file = ui["mri-file"].files[0];
  if (!file) return;
  ui["mri-file"].value = "";
  const status = ui["scan-status"];
  setBusy(true);
  status.classList.remove("error");
  status.textContent = "正在讀取 MRI 並對齊標準腦圖…";
  try {
    if (!/\.nii(\.gz)?$/i.test(file.name)) throw new Error("請選擇 .nii 或 .nii.gz 檔案。");
    const data = await fetchJson("/api/mri", {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream" },
      body: file,
    });
    const uploaded = decode(data.voxels);
    if (uploaded.length !== template.mri.length) throw new Error("影像尺寸與標準腦圖不符。");
    template.uploaded = uploaded;
    template.uploadStatus = data.message;
    let option = ui.background.querySelector('option[value="uploaded"]');
    if (!option) {
      option = new Option("", "uploaded");
      ui.background.add(option);
    }
    option.textContent = file.name;
    ui.background.value = "uploaded";
    setResult(undefined);
    updateBackground();
    setStatus("已載入 MRI。請確認 NIHSS 分數後按「執行模擬」。");
  } catch (error) {
    status.classList.add("error");
    status.textContent = `未載入新影像。${error.message}`;
  } finally {
    setBusy(false);
  }
}

function updateTransparency() {
  ui.percent.value = `${ui.transparency.value}%`;
  renderSlices();
}

async function simulate() {
  const scores = Object.fromEntries([...inputs].map(([code, select]) => {
    const value = select.value;
    return [code, value === "" ? null : value === "UN" ? "UN" : Number(value)];
  }));
  setBusy(true);
  setResult(undefined);
  setStatus("正在產生模擬結果…");
  try {
    const data = await fetchJson("/api/demo", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(scores),
    });
    for (const map of Object.values(data)) {
      map.voxels = decode(map.voxels);
      if (map.voxels.length !== template.mri.length) throw new Error("結果與底圖尺寸不符。");
    }
    setResult(data);
    setStatus("MRI 用於影像對照，定位結果由 NIHSS 分數模擬。");
  } catch (error) {
    setStatus(error.message, true);
  } finally {
    setBusy(false);
  }
}

function restoreExample() {
  for (const [code, input] of inputs) input.value = template.scores[code];
  formChanged();
  ui.background.value = "mri";
  ui.background.querySelector('option[value="uploaded"]')?.remove();
  delete template.uploaded;
  delete template.uploadStatus;
  ui.transparency.value = ui.transparency.defaultValue;
  updateTransparency();
  updateBackground();
  resetSlices();
  chooseLayer("fusion");
  return simulate();
}

async function loadDemo() {
  try {
    const data = await fetchJson("/api/demo");
    template = { ...data, voxels: decode(data.voxels), mri: decode(data.mri) };
    for (const view of views) {
      view.slider.max = template.shape[view.axis] - 1;
      view.slider.disabled = false;
    }
    ui.focus.disabled = false;
    await restoreExample();
  } catch (error) {
    setStatus(`無法載入範例。${error.message}`, true);
  }
}

function downloadVolume(file, name) {
  const url = URL.createObjectURL(new Blob([decode(file)], { type: "application/gzip" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = `demo-${name}-MNI152.nii.gz`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

ui["score-fields"].addEventListener("change", formChanged);
ui.reset.addEventListener("click", restoreExample);
ui["scores-form"].addEventListener("submit", (event) => {
  event.preventDefault();
  if (!ui.run.disabled) simulate();
});
ui.focus.addEventListener("click", resetSlices);
ui.background.addEventListener("change", updateBackground);
ui.transparency.addEventListener("input", updateTransparency);
for (const button of buttons) {
  button.addEventListener("click", () => chooseLayer(button.dataset.layer));
}
ui.upload.addEventListener("click", () => ui["mri-file"].click());
ui["mri-file"].addEventListener("change", uploadMRI);
ui.download.addEventListener("click", () => downloadVolume(result[layer].file, layer));

loadDemo();
