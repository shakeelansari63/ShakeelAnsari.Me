/*
 * Pre-paint guard for the server-rendered SEO fallback body.
 *
 * `api/public/page.php` injects a semantic `<main class="seo-fallback">` into
 * #root so crawlers and no-JS clients get the real content before React
 * loads. Without this guard, that plain HTML is briefly visible before React
 * replaces it.
 *
 * This script runs synchronously from <head>, before <body> is parsed:
 *   1. It adds `seo-js` to <html>. `ui/index.html` hides
 *      `html.seo-js .seo-fallback`, so the fallback never paints for
 *      JS-enabled visitors.
 *   2. It paints the initial page background from the saved/system theme so
 *      the hidden window shows the app's background instead of a white flash.
 *   3. If React never removes the fallback (bundle failed or is very slow),
 *      the timeout removes `seo-js` after 6s so the content becomes visible.
 *
 * No-JS clients never run this script, so they still see the fallback.
 */
(function () {
  var root = document.documentElement;
  root.classList.add('seo-js');

  try {
    var saved = window.localStorage.getItem('theme');
    var dark =
      saved === 'dark' ||
      (saved !== 'light' &&
        typeof window.matchMedia === 'function' &&
        window.matchMedia('(prefers-color-scheme: dark)').matches);
    root.style.backgroundColor = dark ? '#000000' : '#f2f2f2';
  } catch (error) {
    root.style.backgroundColor = '#f2f2f2';
  }

  window.setTimeout(function () {
    if (document.querySelector('.seo-fallback')) {
      root.classList.remove('seo-js');
    }
  }, 6000);
})();
