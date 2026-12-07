(function () {
  function scrollChatToBottom() {
    const area = document.getElementById("mainArea");
    if (area) {
      area.scrollTop = area.scrollHeight;
    }
  }

  function cleanForBanglaSpeech(raw) {
    return (raw || "")
      .replace(/[*#_`~]/g, " ")
      .replace(/([।.!?])\s*/g, "$1 ")
      .replace(/\s+/g, " ")
      .trim();
  }

  window.noorCleanSpeech = cleanForBanglaSpeech;
  window.noorScrollBottom = scrollChatToBottom;

  window.addEventListener("load", function () {
    setTimeout(scrollChatToBottom, 120);
  });
})();
               
