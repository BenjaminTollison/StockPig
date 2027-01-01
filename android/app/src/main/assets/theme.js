"use strict";
/* Sets light or dark before the page is first drawn. The app decides; a browser follows the system. */
window.themed = () => {
  const dark = window.Phone ? window.Phone.dark() : matchMedia("(prefers-color-scheme: dark)").matches;
  document.documentElement.dataset.theme = dark ? "dark" : "light";
};
themed();
