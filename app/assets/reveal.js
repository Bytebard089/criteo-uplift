(function waitForBars(tries = 0) {
  // Bars grow from zero when the finding scrolls into view, so the gap between them is the thing you see move.
  const bars = document.querySelector(".cu-bars");
  if (!bars) {
    if (tries < 200) requestAnimationFrame(() => waitForBars(tries + 1));
    return;
  }
  if (matchMedia("(prefers-reduced-motion: reduce)").matches || !("IntersectionObserver" in window)) {
    bars.classList.add("is-in");
    return;
  }
  const io = new IntersectionObserver((entries) => {
    if (entries.some((e) => e.isIntersecting)) { bars.classList.add("is-in"); io.disconnect(); }
  }, { threshold: 0.4 });
  io.observe(bars);
})();
