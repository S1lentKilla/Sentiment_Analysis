const textInput = document.getElementById("textInput");
const maxLenInput = document.getElementById("maxLen");
const analyzeBtn = document.getElementById("analyzeBtn");
const statusEl = document.getElementById("status");
const predictedLabelEl = document.getElementById("predictedLabel");
const predictedIdEl = document.getElementById("predictedId");
const modelSourceEl = document.getElementById("modelSource");
const languageSourceEl = document.getElementById("languageSource");
const probabilityListEl = document.getElementById("probabilityList");

const fallbackLabels = ["negative", "neutral", "positive"];

function setStatus(msg, isError = false) {
  statusEl.textContent = msg;
  statusEl.style.color = isError ? "#b42318" : "#6f6a5f";
}

function renderModelSource(modelTag, source) {
  if (modelTag) {
    modelSourceEl.textContent = modelTag;
    return;
  }
  modelSourceEl.textContent = source === "english" ? "英文模型" : "中文模型";
}

function renderLanguageTag(languageTag) {
  languageSourceEl.textContent = `语言: ${languageTag || "-"}`;
}

function renderProbabilities(probabilities, labels, predictedLabel) {
  probabilityListEl.innerHTML = "";

  probabilities.forEach((p, idx) => {
    const label = (labels && labels[idx]) || fallbackLabels[idx] || `class_${idx}`;
    const percent = (p * 100).toFixed(2);

    const item = document.createElement("div");
    item.className = "prob-item";

    const head = document.createElement("div");
    head.className = "prob-item-head";
    head.innerHTML = `<strong>${label}</strong><span>${percent}%</span>`;

    const bar = document.createElement("div");
    bar.className = "prob-bar";
    const fill = document.createElement("span");
    fill.style.width = `${percent}%`;
    if (label === predictedLabel) {
      fill.style.background = "linear-gradient(90deg, #16a34a, #15803d)";
    }

    bar.appendChild(fill);
    item.appendChild(head);
    item.appendChild(bar);
    probabilityListEl.appendChild(item);
  });
}

async function analyzeText() {
  const text = textInput.value.trim();
  const maxLength = Number(maxLenInput.value) || 128;

  if (!text) {
    setStatus("请输入待分析文本", true);
    return;
  }

  analyzeBtn.disabled = true;
  setStatus("模型推理中，请稍候...");

  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: {
        "Content-Type": "application/json"
      },
      body: JSON.stringify({ text, max_length: maxLength })
    });

    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }

    const data = await response.json();
    predictedLabelEl.textContent = data.predicted_label;
    predictedIdEl.textContent = data.predicted_id;
    renderModelSource(data.model_tag, data.model_source);
    renderLanguageTag(data.language_tag);
    renderProbabilities(data.probabilities || [], data.labels || [], data.predicted_label);
    setStatus("分析完成");
  } catch (err) {
    setStatus(`请求失败: ${err.message}`, true);
  } finally {
    analyzeBtn.disabled = false;
  }
}

analyzeBtn.addEventListener("click", analyzeText);
textInput.addEventListener("keydown", (event) => {
  if (event.ctrlKey && event.key === "Enter") {
    analyzeText();
  }
});
