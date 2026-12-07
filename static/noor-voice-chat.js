(function () {
  function forceBottomScroll() {
    const area = document.getElementById("mainArea");
    if (!area) return;
    requestAnimationFrame(() => {
      area.scrollTop = area.scrollHeight + 500;
    });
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

  window.addEventListener("load", () => {
    setTimeout(forceBottomScroll, 150);
  });

  window.noorScrollBottom = forceBottomScroll;
})();
 
