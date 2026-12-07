(function () {
  function forceBottomScroll() {
    const area = document.getElementById("mainArea");
    if (!area) return;
    requestAnimationFrame(() => {
      area.scrollTop = area.scrollHeight + 600;
    });
  }

  function cleanFastBanglaText(raw) {
    return (raw || "")
      .replace(/[*#_`~]/g, " ")
      .replace(/[:;—–-]/g, ", ")
      .replace(/\s+/g, " ")
      .trim();
  }

  function speakSmoothFast(rawText, prefs, onStart, onEnd) {
    const clean = cleanFastBanglaText(rawText);
    if (!clean) return false;

    if (window.speechSynthesis) {
      try {
        window.speechSynthesis.cancel();
      } catch (e) {}
    }

    const voices = window.speechSynthesis ? (window.speechSynthesis.getVoices() || []) : [];
    const bnVoice = voices.find(v => {
      const lang = (v.lang || "").toLowerCase();
      const name = (v.name || "").toLowerCase();
      return lang.startsWith("bn") || name.includes("bangla") || name.includes("bengali");
    });

    if (!window.speechSynthesis || !bnVoice) {
      return false;
    }

    const baseSpeed = Number(prefs && prefs.speed) || 1.0;
    const fastRate = Math.max(1.05, Math.min(1.45, baseSpeed * 1.18));
    const utter = new SpeechSynthesisUtterance(clean);
    utter.voice = bnVoice;
    utter.lang = bnVoice.lang || "bn-BD";
    utter.rate = fastRate;
    utter.pitch = (prefs && prefs.style === "Warm") ? 1.04 : 1.0;

    utter.onstart = () => {
      if (typeof onStart === "function") onStart();
    };
    utter.onend = () => {
      if (typeof onEnd === "function") onEnd();
    };
    utter.onerror = () => {
      if (typeof onEnd === "function") onEnd();
    };

    window.speechSynthesis.speak(utter);
    return true;
  }

  const observer = new MutationObserver(() => {
    forceBottomScroll();
  });

  window.addEventListener("DOMContentLoaded", () => {
    const area = document.getElementById("mainArea");
    if (area) {
      observer.observe(area, { childList: true, subtree: true, characterData: true });
      forceBottomScroll();
    }
  });

  window.noorScrollBottom = forceBottomScroll;
  window.noorSpeakFast = speakSmoothFast;
})();
          
