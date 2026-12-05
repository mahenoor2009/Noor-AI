(() => {
  const STORAGE_KEYS = {
    CHATS: "noor_ai_chats_v1",
    ACTIVE_ID: "noor_ai_active_chat_v1",
    SETTINGS: "noor_ai_settings_v1",
    USER: "noor_ai_user_v1",
  };

  const state = {
    chats: [],
    activeChatId: null,
    isGenerating: false,
    settings: {
      displayName: "You",
      customInstruction: "",
      temperature: 0.7,
    },
    user: null,
    serverConfig: {
      app_name: "Noor AI Assistant",
      short_name: "Noor AI",
      model: "gemini-3.8-flash",
      google_client_id: "",
      api_configured: true,
    },
  };

  const el = {
    sidebar: document.getElementById("sidebar"),
    sidebarBackdrop: document.getElementById("sidebarBackdrop"),
    openSidebarBtn: document.getElementById("openSidebarBtn"),
    closeSidebarBtn: document.getElementById("closeSidebarBtn"),
    newChatBtn: document.getElementById("newChatBtn"),
    chatHistoryList: document.getElementById("chatHistoryList"),
    clearChatBtn: document.getElementById("clearChatBtn"),
    activeModelLabel: document.getElementById("activeModelLabel"),
    chatViewport: document.getElementById("chatViewport"),
    welcomeScreen: document.getElementById("welcomeScreen"),
    messagesList: document.getElementById("messagesList"),
    chatForm: document.getElementById("chatForm"),
    messageInput: document.getElementById("messageInput"),
    sendBtn: document.getElementById("sendBtn"),
    authContainer: document.getElementById("authContainer"),
    openSettingsBtn: document.getElementById("openSettingsBtn"),
    closeSettingsBtn: document.getElementById("closeSettingsBtn"),
    settingsModal: document.getElementById("settingsModal"),
    displayNameInput: document.getElementById("displayNameInput"),
    customInstructionInput: document.getElementById("customInstructionInput"),
    temperatureRange: document.getElementById("temperatureRange"),
    tempValue: document.getElementById("tempValue"),
    saveSettingsBtn: document.getElementById("saveSettingsBtn"),
    deleteAllChatsBtn: document.getElementById("deleteAllChatsBtn"),
    toast: document.getElementById("toast"),
  };

  function showToast(msg) {
    el.toast.textContent = msg;
    el.toast.classList.add("show");
    clearTimeout(showToast._timer);
    showToast._timer = setTimeout(() => el.toast.classList.remove("show"), 2600);
  }

  function generateId() {
    return "chat_" + Date.now() + "_" + Math.random().toString(36).slice(2, 7);
  }

  function saveState() {
    localStorage.setItem(STORAGE_KEYS.CHATS, JSON.stringify(state.chats));
    if (state.activeChatId) {
      localStorage.setItem(STORAGE_KEYS.ACTIVE_ID, state.activeChatId);
    }
    localStorage.setItem(STORAGE_KEYS.SETTINGS, JSON.stringify(state.settings));
    if (state.user) {
      localStorage.setItem(STORAGE_KEYS.USER, JSON.stringify(state.user));
    } else {
      localStorage.removeItem(STORAGE_KEYS.USER);
    }
  }

  function loadState() {
    try {
      const savedChats = JSON.parse(localStorage.getItem(STORAGE_KEYS.CHATS) || "[]");
      if (Array.isArray(savedChats)) state.chats = savedChats;
      state.activeChatId = localStorage.getItem(STORAGE_KEYS.ACTIVE_ID);

      const savedSettings = JSON.parse(localStorage.getItem(STORAGE_KEYS.SETTINGS) || "null");
      if (savedSettings) state.settings = { ...state.settings, ...savedSettings };

      const savedUser = JSON.parse(localStorage.getItem(STORAGE_KEYS.USER) || "null");
      if (savedUser) state.user = savedUser;
    } catch (e) {
      console.warn("State load warning:", e);
    }
  }

  function getActiveChat() {
    return state.chats.find((c) => c.id === state.activeChatId) || null;
  }

  function createNewChat(switchImmediately = true) {
    const newChat = {
      id: generateId(),
      title: "নতুন কথোপকথন",
      createdAt: Date.now(),
      messages: [],
    };
    state.chats.unshift(newChat);
    if (switchImmediately) state.activeChatId = newChat.id;
    saveState();
    renderHistory();
    renderMessages();
    closeMobileSidebar();
    el.messageInput.focus();
    return newChat;
  }

  function deleteChat(id) {
    state.chats = state.chats.filter((c) => c.id !== id);
    if (state.activeChatId === id) {
      state.activeChatId = state.chats.length ? state.chats[0].id : null;
    }
    saveState();
    renderHistory();
    renderMessages();
    showToast("চ্যাট মুছে ফেলা হয়েছে");
  }

  function renameChat(id) {
    const chat = state.chats.find((c) => c.id === id);
    if (!chat) return;
    const nextTitle = prompt("চ্যাটের নতুন নাম দিন:", chat.title);
    if (nextTitle && nextTitle.trim()) {
      chat.title = nextTitle.trim().slice(0, 60);
      saveState();
      renderHistory();
    }
  }

  function renderMarkdown(rawText) {
    if (typeof marked === "undefined") {
      const div = document.createElement("div");
      div.textContent = rawText;
      return div.innerHTML;
    }

    marked.setOptions({ breaks: true, gfm: true });
    const temp = document.createElement("div");
    temp.innerHTML = marked.parse(rawText);

    temp.querySelectorAll("pre").forEach((pre) => {
      const codeEl = pre.querySelector("code");
      const langClass = codeEl
        ? Array.from(codeEl.classList).find((c) => c.startsWith("language-"))
        : "";
      const lang = langClass ? langClass.replace("language-", "") : "code";

      if (codeEl && typeof hljs !== "undefined") {
        hljs.highlightElement(codeEl);
      }

      const wrapper = document.createElement("div");
      wrapper.className = "code-block-wrapper";

      const header = document.createElement("div");
      header.className = "code-block-header";
      header.innerHTML = `<span>${lang}</span><button type="button" class="copy-code-btn">Copy</button>`;

      pre.parentNode.insertBefore(wrapper, pre);
      wrapper.appendChild(header);
      wrapper.appendChild(pre);
    });

    return temp.innerHTML;
  }

  function renderHistory() {
    el.chatHistoryList.innerHTML = "";
    if (!state.chats.length) {
      el.chatHistoryList.innerHTML = `<div style="padding:10px 8px;color:var(--text-muted);font-size:0.84rem;">কোনো সংরক্ষিত চ্যাট নেই।</div>`;
      return;
    }

    state.chats.forEach((chat) => {
      const item = document.createElement("div");
      item.className = `history-item ${chat.id === state.activeChatId ? "active" : ""}`;
      item.setAttribute("role", "listitem");

      const titleSpan = document.createElement("span");
      titleSpan.className = "history-title";
      titleSpan.textContent = chat.title;
      titleSpan.onclick = () => {
        if (state.isGenerating) return;
        state.activeChatId = chat.id;
        saveState();
        renderHistory();
        renderMessages();
        closeMobileSidebar();
      };

      const actions = document.createElement("div");
      actions.className = "history-actions";

      const renameBtn = document.createElement("button");
      renameBtn.className = "mini-btn";
      renameBtn.title = "Rename";
      renameBtn.innerHTML = `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 20h9"/><path d="M16.5 3.5a2.121 2.121 0 0 1 3 3L7 19l-4 1 1-4L16.5 3.5z"/></svg>`;
      renameBtn.onclick = (e) => {
        e.stopPropagation();
        renameChat(chat.id);
      };

      const delBtn = document.createElement("button");
      delBtn.className = "mini-btn delete";
      delBtn.title = "Delete";
      delBtn.innerHTML = `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/></svg>`;
      delBtn.onclick = (e) => {
        e.stopPropagation();
        deleteChat(chat.id);
      };

      actions.append(renameBtn, delBtn);
      item.append(titleSpan, actions);
      el.chatHistoryList.appendChild(item);
    });
  }

  function renderMessages() {
    const activeChat = getActiveChat();
    el.messagesList.innerHTML = "";

    if (!activeChat || activeChat.messages.length === 0) {
      el.welcomeScreen.style.display = "block";
      return;
    }

    el.welcomeScreen.style.display = "none";

    activeChat.messages.forEach((msg, index) => {
      const row = document.createElement("div");
      row.className = `message-row ${msg.role === "user" ? "user" : "assistant"}`;

      const avatar = document.createElement("div");
      avatar.className = "msg-avatar";
      if (msg.role === "user") {
        const nameSource = (state.user && state.user.name) || state.settings.displayName || "U";
        avatar.textContent = nameSource.charAt(0).toUpperCase();
      } else {
        avatar.textContent = "N";
      }

      const contentWrap = document.createElement("div");
      contentWrap.className = "msg-content-wrap";

      const bubble = document.createElement("div");
      bubble.className = "msg-bubble";
      if (msg.role === "user") {
        bubble.textContent = msg.content;
      } else {
        bubble.innerHTML = renderMarkdown(msg.content);
      }

      contentWrap.appendChild(bubble);

      if (msg.role === "model") {
        const actionBar = document.createElement("div");
        actionBar.className = "msg-actions";

        const copyBtn = document.createElement("button");
        copyBtn.className = "action-chip";
        copyBtn.textContent = "Copy";
        copyBtn.onclick = async () => {
          try {
            await navigator.clipboard.writeText(msg.content);
            showToast("উত্তর কপি হয়েছে");
          } catch (_) {
            showToast("কপি করা সম্ভব হয়নি");
          }
        };
        actionBar.appendChild(copyBtn);

        if (index === activeChat.messages.length - 1 && !state.isGenerating) {
          const regenBtn = document.createElement("button");
          regenBtn.className = "action-chip";
          regenBtn.textContent = "Regenerate";
          regenBtn.onclick = () => regenerateLastResponse();
          actionBar.appendChild(regenBtn);
        }

        contentWrap.appendChild(actionBar);
      }

      row.append(avatar, contentWrap);
      el.messagesList.appendChild(row);
    });

    scrollToBottom();
  }

  function showTypingIndicator() {
    const row = document.createElement("div");
    row.id = "typingIndicatorRow";
    row.className = "message-row assistant";
    row.innerHTML = `
      <div class="msg-avatar">N</div>
      <div class="msg-content-wrap">
        <div class="msg-bubble">
          <div class="typing-dots"><span></span><span></span><span></span></div>
        </div>
      </div>
    `;
    el.messagesList.appendChild(row);
    scrollToBottom();
  }

  function removeTypingIndicator() {
    const existing = document.getElementById("typingIndicatorRow");
    if (existing) existing.remove();
  }

  function scrollToBottom() {
    requestAnimationFrame(() => {
      el.chatViewport.scrollTop = el.chatViewport.scrollHeight;
    });
  }

  async function sendMessage(textOverride = null) {
    const rawText = textOverride !== null ? textOverride : el.messageInput.value;
    const trimmed = rawText.trim();
    if (!trimmed || state.isGenerating) return;

    let chat = getActiveChat();
    if (!chat) chat = createNewChat(true);

    if (chat.messages.length === 0) {
      chat.title = trimmed.length > 36 ? trimmed.slice(0, 36) + "..." : trimmed;
    }

    chat.messages.push({ role: "user", content: trimmed });
    el.messageInput.value = "";
    autoResizeTextarea();
    updateSendButton();

    state.isGenerating = true;
    saveState();
    renderHistory();
    renderMessages();
    showTypingIndicator();

    try {
      const historyPayload = chat.messages.slice(0, -1).map((m) => ({
        role: m.role,
        content: m.content,
      }));

      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: trimmed,
          history: historyPayload,
          system_prompt: state.settings.customInstruction || null,
          temperature: Number(state.settings.temperature),
        }),
      });

      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `Request failed (${res.status})`);

      chat.messages.push({ role: "model", content: data.reply });
      el.activeModelLabel.textContent = state.serverConfig.app_name || "Noor AI Assistant";
    } catch (err) {
      chat.messages.push({
        role: "model",
        content: `**সমস্যা হয়েছে:** ${err.message || "নেটওয়ার্ক সংযোগে সমস্যা হয়েছে। আবার চেষ্টা করুন।"}`,
      });
    } finally {
      state.isGenerating = false;
      removeTypingIndicator();
      saveState();
      renderMessages();
      updateSendButton();
    }
  }

  async function regenerateLastResponse() {
    const chat = getActiveChat();
    if (!chat || state.isGenerating || chat.messages.length < 2) return;
    if (chat.messages[chat.messages.length - 1].role === "model") {
      chat.messages.pop();
    }
    const lastUserMsg = chat.messages.pop();
    if (lastUserMsg && lastUserMsg.role === "user") {
      await sendMessage(lastUserMsg.content);
    }
  }

  function openMobileSidebar() {
    el.sidebar.classList.add("open");
    el.sidebarBackdrop.classList.add("open");
  }

  function closeMobileSidebar() {
    el.sidebar.classList.remove("open");
    el.sidebarBackdrop.classList.remove("open");
  }

  function autoResizeTextarea() {
    el.messageInput.style.height = "auto";
    el.messageInput.style.height = Math.min(el.messageInput.scrollHeight, 160) + "px";
  }

  function updateSendButton() {
    el.sendBtn.disabled = state.isGenerating || el.messageInput.value.trim().length === 0;
  }

  function renderAuthSection() {
    if (state.user) {
      el.authContainer.innerHTML = `
        <div class="user-pill">
          <img class="user-avatar" src="${state.user.picture}" alt="Avatar" />
          <span style="white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">${state.user.name}</span>
        </div>
        <button id="signOutBtn" class="mini-btn" title="Sign out">Out</button>
      `;
      document.getElementById("signOutBtn").onclick = () => {
        state.user = null;
        saveState();
        renderAuthSection();
        renderMessages();
        showToast("সাইন আউট হয়েছে");
      };
      return;
    }

    if (state.serverConfig.google_client_id && window.google && window.google.accounts) {
      el.authContainer.innerHTML = `<div id="googleBtnSlot"></div>`;
      window.google.accounts.id.initialize({
        client_id: state.serverConfig.google_client_id,
        callback: (response) => {
          try {
            const payload = JSON.parse(atob(response.credential.split(".")[1]));
            state.user = {
              name: payload.name || "Google User",
              email: payload.email || "",
              picture: payload.picture || "",
            };
            state.settings.displayName = state.user.name;
            saveState();
            renderAuthSection();
            renderMessages();
            showToast(`স্বাগতম, ${state.user.name}`);
          } catch (e) {
            showToast("Google Sign-In ব্যর্থ হয়েছে");
          }
        },
      });
      window.google.accounts.id.renderButton(document.getElementById("googleBtnSlot"), {
        theme: "filled_black",
        size: "medium",
        width: 220,
      });
    } else {
      const name = state.settings.displayName || "Guest";
      el.authContainer.innerHTML = `
        <div class="user-pill">
          <div class="user-avatar">${name.charAt(0).toUpperCase()}</div>
          <span>${name}</span>
        </div>
        <span style="font-size:0.74rem;color:var(--text-muted);">Noor AI</span>
      `;
    }
  }

  async function loadServerConfig() {
    try {
      const res = await fetch("/api/config");
      if (res.ok) {
        state.serverConfig = await res.json();
        document.title = state.serverConfig.app_name || "Noor AI Assistant";
        el.activeModelLabel.textContent = state.serverConfig.app_name || "Noor AI Assistant";
        if (!state.serverConfig.api_configured) {
          showToast("সতর্কতা: সার্ভারে GEMINI_API_KEY সেট করা নেই");
        }
      }
    } catch (e) {
      console.warn("Config load failed:", e);
    }
    renderAuthSection();
  }

  function bindEvents() {
    el.openSidebarBtn.onclick = openMobileSidebar;
    el.closeSidebarBtn.onclick = closeMobileSidebar;
    el.sidebarBackdrop.onclick = closeMobileSidebar;

    el.newChatBtn.onclick = () => createNewChat(true);

    el.clearChatBtn.onclick = () => {
      const chat = getActiveChat();
      if (!chat || !chat.messages.length) return;
      if (confirm("এই কথোপকথনের সব মেসেজ মুছে ফেলবেন?")) {
        chat.messages = [];
        chat.title = "নতুন কথোপকথন";
        saveState();
        renderHistory();
        renderMessages();
        showToast("চ্যাট ক্লিয়ার করা হয়েছে");
      }
    };

    el.messageInput.addEventListener("input", () => {
      autoResizeTextarea();
      updateSendButton();
    });

    el.messageInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        sendMessage();
      }
    });

    el.chatForm.addEventListener("submit", (e) => {
      e.preventDefault();
      sendMessage();
    });

    document.querySelectorAll(".prompt-card").forEach((card) => {
      card.addEventListener("click", () => {
        const promptText = card.getAttribute("data-prompt");
        if (promptText) sendMessage(promptText);
      });
    });

    el.messagesList.addEventListener("click", async (e) => {
      if (e.target.classList.contains("copy-code-btn")) {
        const wrapper = e.target.closest(".code-block-wrapper");
        const codeText = wrapper ? wrapper.querySelector("code").innerText : "";
        await navigator.clipboard.writeText(codeText);
        e.target.textContent = "Copied!";
        setTimeout(() => (e.target.textContent = "Copy"), 1800);
      }
    });

    el.openSettingsBtn.onclick = () => {
      el.displayNameInput.value = state.settings.displayName || "";
      el.customInstructionInput.value = state.settings.customInstruction || "";
      el.temperatureRange.value = state.settings.temperature;
      el.tempValue.textContent = state.settings.temperature;
      el.settingsModal.classList.remove("hidden");
    };

    el.closeSettingsBtn.onclick = () => el.settingsModal.classList.add("hidden");
    el.settingsModal.onclick = (e) => {
      if (e.target === el.settingsModal) el.settingsModal.classList.add("hidden");
    };

    el.temperatureRange.oninput = () => {
      el.tempValue.textContent = el.temperatureRange.value;
    };

    el.saveSettingsBtn.onclick = () => {
      state.settings.displayName = el.displayNameInput.value.trim() || "You";
      state.settings.customInstruction = el.customInstructionInput.value.trim();
      state.settings.temperature = parseFloat(el.temperatureRange.value);
      saveState();
      renderAuthSection();
      renderMessages();
      el.settingsModal.classList.add("hidden");
      showToast("সেটিংস সেভ হয়েছে");
    };

    el.deleteAllChatsBtn.onclick = () => {
      if (confirm("সংরক্ষিত সব চ্যাট চিরতরে মুছে ফেলবেন?")) {
        state.chats = [];
        state.activeChatId = null;
        saveState();
        renderHistory();
        renderMessages();
        el.settingsModal.classList.add("hidden");
        showToast("সব চ্যাট মুছে ফেলা হয়েছে");
      }
    };
  }

  loadState();
  bindEvents();
  renderHistory();
  renderMessages();
  loadServerConfig();
})();
                                          
