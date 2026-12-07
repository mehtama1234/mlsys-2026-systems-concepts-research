// Builds dist-web/index.html: one self-contained file that opens from disk with no server.
// Usage: node build-static.mjs   (needs esbuild; set ESBUILD to its path if it is not on PATH)
import { execFileSync } from 'node:child_process';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = dirname(fileURLToPath(import.meta.url));
const game = join(root, 'game');
const esbuild = process.env.ESBUILD || 'esbuild';
const run = (args) => execFileSync(esbuild, args, { encoding: 'utf8', maxBuffer: 1 << 28 });

const css = ['style-pack/entry.css', 'shell.css', 'tutorial.css', 'scene.css']
  .map((file) => run([join(game, file), '--bundle', '--minify', '--loader:.woff2=dataurl', '--loader:.png=dataurl', '--loader:.ogg=dataurl'])).join('\n');
const js = run([join(game, 'shell.js'), '--bundle', '--minify', '--format=esm', '--target=es2022']);
const i18n = JSON.stringify({ en: JSON.parse(readFileSync(join(game, 'i18n/en.json'), 'utf8')) });
const classic = ['ga-kernel.js', 'rules.js'].map((f) => readFileSync(join(game, f), 'utf8')).join('\n');

let html = readFileSync(join(game, 'index.html'), 'utf8');
html = html.replace(/\s*<link rel="stylesheet"[^>]*>/g, '')
  .replace(/\s*<script src="ga-kernel.js"><\/script>\s*<script src="rules.js"><\/script>\s*<script type="module" src="shell.js"><\/script>/, '');
const safe = (text) => text.replace(/<\/script/gi, '<\\/script');
html = html.replace('</head>', `<style>${css}</style>\n</head>`)
  .replace('</body>', `<script>window.__GA_I18N__=${safe(i18n)};</script>\n<script>${safe(classic)}</script>\n<script type="module">${safe(js)}</script>\n</body>`);
mkdirSync(join(root, 'dist-web'), { recursive: true });
writeFileSync(join(root, 'dist-web/index.html'), html);
console.log('dist-web/index.html', (html.length / 1024).toFixed(0) + ' KB');
