// For an outdated WebView, in which app.js does not run at all (it needs Chrome 87 or
// later): say so instead of an empty page. Plain old JavaScript on purpose.
window.addEventListener("load", function () {
  if (!window.kstruct) document.getElementById("old").hidden = false;
});
