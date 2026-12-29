const input = document.getElementById("news-input");
const count = document.getElementById("char-count");
const predictBtn = document.getElementById("predict-btn");
const clearBtn = document.getElementById("clear-btn");
const resultEmpty = document.getElementById("result-empty");
const resultContent = document.getElementById("result-content");
const loading = document.getElementById("loading");
const errorBox = document.getElementById("error-box");
const noteBox = document.getElementById("result-note");
const noteText = document.getElementById("note-text");
let busy = false;

const descMap = {"故事":"news_story","文化":"news_culture","娱乐":"news_entertainment","体育":"news_sports","财经":"news_finance","房产":"news_house","汽车":"news_car","教育":"news_edu","科技":"news_tech","军事":"news_military","旅游":"news_travel","国际":"news_world","股票":"news_stock","农业":"news_agriculture","游戏":"news_game"};

function syncCount() { count.textContent = input.value.length; }
input.addEventListener("input", syncCount);
syncCount();

clearBtn.addEventListener("click", () => {
  input.value = "";
  syncCount();
  input.focus();
});
input.addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") { e.preventDefault(); runPrediction(); }
});
predictBtn.addEventListener("click", runPrediction);

document.querySelectorAll(".chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    input.value = chip.dataset.text;
    syncCount();
    runPrediction();
  });
});

async function runPrediction() {
  if (busy) return;
  const text = input.value.trim();
  if (!text) { showError("请先输入一条新闻标题。"); input.focus(); return; }
  busy = true;
  predictBtn.disabled = true;
  errorBox.hidden = true;
  loading.hidden = false;
  resultEmpty.hidden = true;
  resultContent.hidden = true;
  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({text}),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "分类失败");
    renderResult(data);
  } catch (err) {
    showError(err.message || String(err));
  } finally {
    busy = false;
    predictBtn.disabled = false;
    loading.hidden = true;
  }
}

function renderResult(data) {
  resultEmpty.hidden = true;
  resultContent.hidden = false;
  document.getElementById("pred-label").textContent = data.label;
  document.getElementById("pred-desc").textContent = descMap[data.label] || "";
  const conf = data.confidence;
  document.getElementById("pred-confidence").textContent = Math.round(conf * 100) + "%";
  const ring = document.getElementById("confidence-ring");
  ring.style.setProperty("--angle", Math.round(conf * 360) + "deg");

  const list = document.getElementById("bar-list");
  list.innerHTML = "";
  data.top3.forEach((item, idx) => {
    const row = document.createElement("div");
    row.className = "bar-item";
    row.innerHTML = `
      <span class="bar-rank">0${idx + 1}</span>
      <div class="bar-info">
        <div class="bar-name-row"><span class="bar-name">${item.label}</span><span class="bar-en">${descMap[item.label] || ""}</span></div>
        <div class="bar-track"><div class="bar-fill" style="width:0"></div></div>
      </div>
      <span class="bar-prob">${(item.prob * 100).toFixed(1)}%</span>`;
    list.appendChild(row);
    requestAnimationFrame(() => {
      setTimeout(() => { row.querySelector(".bar-fill").style.width = Math.max(2, item.prob * 100) + "%"; }, 40 + idx * 50);
    });
  });

  if (data.low_confidence) {
    noteBox.classList.add("warn");
    noteText.textContent = "最高置信度低于 0.35，模型对此标题不够确定，建议人工复核 Top-3 候选。";
  } else {
    noteBox.classList.remove("warn");
    noteText.textContent = "概率由 softmax 归一化得到，仅反映模型倾向，不等同于事实正确性保证。";
  }
}

function showError(msg) {
  resultContent.hidden = true;
  resultEmpty.hidden = true;
  errorBox.hidden = false;
  errorBox.textContent = "无法完成分类：" + msg;
}

window.addEventListener("load", () => { setTimeout(runPrediction, 180); });
