"use strict";

(function () {
  const ASK_TIMEOUT_MS = 120000;

  const healthBadge = document.getElementById("health-badge");
  const healthUrl = document.getElementById("health-url");
  const healthModel = document.getElementById("health-model");
  const healthDetail = document.getElementById("health-detail");

  const docBadge = document.getElementById("doc-badge");
  const docSource = document.getElementById("doc-source");
  const docPages = document.getElementById("doc-pages");
  const docChunks = document.getElementById("doc-chunks");
  const viewPdfLink = document.getElementById("view-pdf-link");

  const chatHistory = document.getElementById("chat-history");
  const emptyState = document.getElementById("empty-state");
  const loadingIndicator = document.getElementById("loading-indicator");
  const errorBanner = document.getElementById("error-banner");

  const askForm = document.getElementById("ask-form");
  const questionInput = document.getElementById("question-input");
  const sendBtn = document.getElementById("send-btn");
  const clearChatBtn = document.getElementById("clear-chat-btn");
  const suggestionChips = Array.from(document.querySelectorAll(".chip[data-question]"));

  let isSubmitting = false;

  function setPill(el, text, variant) {
    el.textContent = text;
    el.className = "status-pill " + variant;
  }

  function showError(message) {
    errorBanner.textContent = message;
    errorBanner.classList.remove("hidden");
  }

  function clearError() {
    errorBanner.textContent = "";
    errorBanner.classList.add("hidden");
  }

  function setLoadingState(loading) {
    isSubmitting = loading;
    sendBtn.disabled = loading;
    questionInput.disabled = loading;
    clearChatBtn.disabled = loading;
    suggestionChips.forEach(function (chip) {
      chip.disabled = loading;
    });

    if (loading) {
      loadingIndicator.classList.remove("hidden");
    } else {
      loadingIndicator.classList.add("hidden");
    }
  }

  async function loadHealthStatus() {
    try {
      const response = await fetch("/health");
      if (!response.ok) {
        throw new Error("Health endpoint returned HTTP " + response.status);
      }
      const data = await response.json();
      healthUrl.textContent = data.ollama_url || "—";
      healthModel.textContent = data.required_model || "—";

      if (data.status === "ok" && data.ollama_reachable && data.model_installed) {
        setPill(healthBadge, "Ready", "status-ok");
        healthDetail.textContent = "Ollama reachable; model installed.";
      } else if (data.ollama_reachable) {
        setPill(healthBadge, "Model Missing", "status-warn");
        healthDetail.textContent = data.error || "Required model is not installed.";
      } else {
        setPill(healthBadge, "Offline", "status-error");
        healthDetail.textContent = data.error || "Ollama server is unreachable.";
      }
    } catch (err) {
      setPill(healthBadge, "Error", "status-error");
      healthDetail.textContent = err.message || "Failed to check local model status.";
    }
  }

  async function loadDocumentInfo() {
    try {
      const response = await fetch("/document");
      if (!response.ok) {
        throw new Error("Document endpoint returned HTTP " + response.status);
      }
      const data = await response.json();

      if (data.status === "ready") {
        setPill(docBadge, "Indexed", "status-ok");
        docSource.textContent = data.source || "curriculum.pdf";
        docPages.textContent = String(data.page_count || 0) + " pages";
        docChunks.textContent = String(data.chunk_count || 0) + " chunks";
        viewPdfLink.classList.remove("hidden");
      } else {
        setPill(docBadge, "Not Ready", "status-warn");
        docSource.textContent = "—";
        docPages.textContent = "0";
        docChunks.textContent = "0";
        if (data.error) {
          showError(data.error);
        }
      }
    } catch (err) {
      setPill(docBadge, "Error", "status-error");
      showError(err.message || "Failed to load document metadata.");
    }
  }

  function renderTurn(questionText, data) {
    if (emptyState && emptyState.parentNode === chatHistory) {
      emptyState.remove();
    }

    const pair = document.createElement("article");
    pair.className = "message-pair";

    const userBubble = document.createElement("div");
    userBubble.className = "user-bubble";
    userBubble.textContent = questionText;
    pair.appendChild(userBubble);

    const card = document.createElement("div");
    card.className = "answer-card";

    const header = document.createElement("div");
    header.className = "answer-header";

    const badge = document.createElement("span");
    const isAnswered = data.status === "answered";
    badge.className = "answer-badge " + (isAnswered ? "badge-answered" : "badge-insufficient");
    badge.textContent = isAnswered ? "Answered" : "Insufficient Evidence";
    header.appendChild(badge);

    const meta = document.createElement("span");
    meta.className = "answer-meta";
    const seconds = ((Number(data.response_time_ms) || 0) / 1000).toFixed(2);
    meta.textContent = (data.model || "qwen2.5:1.5b") + " • " + seconds + "s";
    header.appendChild(meta);

    card.appendChild(header);

    const answerBody = document.createElement("p");
    answerBody.className = "answer-text";
    answerBody.textContent = data.answer || "";
    card.appendChild(answerBody);

    const citations = Array.isArray(data.citations) ? data.citations : [];
    const passages = Array.isArray(data.supporting_passages) ? data.supporting_passages : [];

    if (citations.length > 0) {
      const citationsRow = document.createElement("div");
      citationsRow.className = "citations-row";

      const label = document.createElement("span");
      label.className = "citations-label";
      label.textContent = "Sources:";
      citationsRow.appendChild(label);

      const seenPages = new Set();
      citations.forEach(function (cite) {
        const pageNum = Number(cite.page_number);
        if (!Number.isFinite(pageNum) || pageNum < 1 || seenPages.has(pageNum)) {
          return;
        }
        seenPages.add(pageNum);

        const link = document.createElement("a");
        link.className = "citation-link";
        link.href = "/document/pdf#page=" + encodeURIComponent(String(pageNum));
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        link.textContent = "Page " + String(pageNum);
        citationsRow.appendChild(link);
      });

      card.appendChild(citationsRow);
    }

    if (passages.length > 0) {
      const details = document.createElement("details");
      details.className = "evidence-details";

      const summary = document.createElement("summary");
      summary.className = "evidence-summary";
      summary.textContent = "View supporting evidence (" + passages.length + ")";
      details.appendChild(summary);

      const list = document.createElement("div");
      list.className = "evidence-list";

      passages.forEach(function (passageText, index) {
        const item = document.createElement("div");
        item.className = "evidence-item";

        const cite = citations[index] || {};
        const itemMeta = document.createElement("div");
        itemMeta.className = "evidence-item-meta";
        itemMeta.textContent =
          (cite.chunk_id || "chunk") +
          " | Page " +
          String(cite.page_number || "?") +
          " | BM25 " +
          String(cite.score !== undefined ? cite.score : "—");
        item.appendChild(itemMeta);

        const itemText = document.createElement("p");
        itemText.className = "evidence-item-text";
        itemText.textContent = passageText;
        item.appendChild(itemText);

        list.appendChild(item);
      });

      details.appendChild(list);
      card.appendChild(details);
    }

    pair.appendChild(card);
    chatHistory.appendChild(pair);
    chatHistory.scrollTop = chatHistory.scrollHeight;
  }

  async function submitQuestion(rawQuestion) {
    if (isSubmitting) {
      return;
    }

    const question = rawQuestion.trim();
    if (!question) {
      showError("Please enter a question before sending.");
      return;
    }

    clearError();
    setLoadingState(true);

    const controller = new AbortController();
    const timeoutId = setTimeout(function () {
      controller.abort();
    }, ASK_TIMEOUT_MS);

    try {
      const response = await fetch("/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: question }),
        signal: controller.signal,
      });

      const payload = await response.json().catch(function () {
        return {};
      });

      if (!response.ok) {
        throw new Error(payload.detail || "Request failed with HTTP " + response.status);
      }

      renderTurn(question, payload);
      questionInput.value = "";
    } catch (err) {
      if (err.name === "AbortError") {
        showError("The local model took too long to respond. Please try again.");
      } else {
        showError(err.message || "Unable to get an answer from the local server.");
      }
    } finally {
      clearTimeout(timeoutId);
      setLoadingState(false);
      questionInput.focus();
    }
  }

  askForm.addEventListener("submit", function (event) {
    event.preventDefault();
    submitQuestion(questionInput.value);
  });

  suggestionChips.forEach(function (chip) {
    chip.addEventListener("click", function () {
      const q = chip.getAttribute("data-question") || "";
      questionInput.value = q;
      submitQuestion(q);
    });
  });

  clearChatBtn.addEventListener("click", function () {
    if (isSubmitting) {
      return;
    }
    clearError();
    while (chatHistory.firstChild) {
      chatHistory.removeChild(chatHistory.firstChild);
    }
    if (emptyState) {
      chatHistory.appendChild(emptyState);
    }
  });

  loadHealthStatus();
  loadDocumentInfo();
})();
