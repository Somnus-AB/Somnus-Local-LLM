import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import {
  EMPTY_FOLDER_SUMMARY,
  MISSING_FOLDER_SUMMARY,
  UNKNOWN_PROJECT_SUMMARY,
  detectProject,
  folderSlug,
  goalFolderSlug,
  localUrlIn,
  looksLikeServerCommand,
  portFromCode,
  portFromCommand,
  readmeRunCommand,
  sanitizeRunPlan,
} from '../../src/server/reinforce/project';
import { heuristicSuggestion, inspectWorkspace } from '../../src/server/reinforce/suggest';

/** §20 "how to run this project": detection on temp folders for each stack, the README fallback and empty folders. */

let tmp: string;

beforeEach(() => {
  tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-rf-project-'));
});

afterEach(() => {
  fs.rmSync(tmp, { recursive: true, force: true, maxRetries: 10, retryDelay: 50 });
});

function write(rel: string, text: string): void {
  const file = path.join(tmp, ...rel.split('/'));
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, text);
}

function pkg(json: Record<string, unknown>): void {
  write('package.json', JSON.stringify(json, null, 2));
}

describe('detectProject — empty and unknown folders', () => {
  it('reports an empty folder (bookkeeping files only) and a missing folder', async () => {
    let plan = await detectProject(tmp);
    expect(plan).toMatchObject({ kind: 'unknown', run: null, url: null, install: null, test: null, build: null, stack: [], summary: EMPTY_FOLDER_SUMMARY });
    write('.gitignore', 'node_modules\n');
    write('.localclaude/LEARNINGS.md', '- x');
    plan = await detectProject(tmp);
    expect(plan.summary).toBe(EMPTY_FOLDER_SUMMARY);
    expect((await detectProject(path.join(tmp, 'nope'))).summary).toBe(MISSING_FOLDER_SUMMARY);
  });

  it('says it could not tell when nothing runnable is there', async () => {
    write('notes.txt', 'ideas');
    const plan = await detectProject(tmp);
    expect(plan).toMatchObject({ kind: 'unknown', run: null, summary: UNKNOWN_PROJECT_SUMMARY });
  });
});

describe('detectProject — Node', () => {
  it('Vite + React dev server with pnpm, tests and build from scripts', async () => {
    pkg({ scripts: { dev: 'vite', build: 'vite build', test: 'vitest run' }, dependencies: { react: '^19' }, devDependencies: { vite: '^6' } });
    write('pnpm-lock.yaml', '');
    const plan = await detectProject(tmp);
    expect(plan).toMatchObject({
      kind: 'server',
      stack: ['node', 'vite', 'react'],
      install: 'pnpm install',
      build: 'pnpm run build',
      test: 'pnpm test',
      run: 'pnpm run dev',
      url: 'http://localhost:5173',
      readyPattern: 'Local:',
    });
    expect(plan.sources).toContain('package.json');
    expect(plan.summary).toBe('Node (Vite + React) · run `pnpm run dev` → http://localhost:5173 · tests `pnpm test` · build `pnpm run build` · install `pnpm install`');
  });

  it('framework port table and an explicit --port', async () => {
    pkg({ scripts: { dev: 'next dev' }, dependencies: { next: '15', react: '19' } });
    expect(await detectProject(tmp)).toMatchObject({ run: 'npm run dev', url: 'http://localhost:3000', stack: ['node', 'next'] });
    pkg({ scripts: { start: 'ng serve' }, dependencies: { '@angular/core': '19' } });
    expect(await detectProject(tmp)).toMatchObject({ run: 'npm start', url: 'http://localhost:4200' });
    pkg({ scripts: { dev: 'astro dev' }, dependencies: { astro: '5' } });
    expect((await detectProject(tmp)).url).toBe('http://localhost:4321');
    pkg({ scripts: { start: 'react-scripts start' }, dependencies: { 'react-scripts': '5', react: '18' } });
    expect(await detectProject(tmp)).toMatchObject({ url: 'http://localhost:3000', stack: ['node', 'cra'] });
    pkg({ scripts: { dev: 'vite --port 4321' }, devDependencies: { vite: '6' } });
    write('yarn.lock', '');
    expect(await detectProject(tmp)).toMatchObject({ run: 'yarn dev', url: 'http://localhost:4321', install: 'yarn install' });
  });

  it('an Express server: start script → entry file → listen(PORT || 3000); the npm default test is ignored', async () => {
    pkg({ scripts: { start: 'node server.js', test: 'echo "Error: no test specified" && exit 1' }, dependencies: { express: '^5' } });
    write('server.js', "const express = require('express');\nconst app = express();\nconst PORT = process.env.PORT || 3000;\napp.listen(PORT, () => console.log('up'));\n");
    const plan = await detectProject(tmp);
    expect(plan).toMatchObject({ kind: 'server', run: 'npm start', url: 'http://localhost:3000', test: null, install: 'npm install', stack: ['node', 'express'] });
    expect(plan.sources).toEqual(['package.json', 'server.js']);
  });

  it('no script: main / server.js → node <file>; a program that exits is a cli; typecheck as the test', async () => {
    pkg({ main: 'lib/cli.js', scripts: { typecheck: 'tsc --noEmit' } });
    write('lib/cli.js', "console.log('hello');\n");
    expect(await detectProject(tmp)).toMatchObject({ kind: 'cli', run: 'node lib/cli.js', url: null, test: 'npm run typecheck', install: null });

    fs.rmSync(path.join(tmp, 'lib'), { recursive: true });
    pkg({ name: 'x' });
    write('app.js', "require('http').createServer((q, s) => s.end('ok')).listen(8085);\n");
    expect(await detectProject(tmp)).toMatchObject({ kind: 'server', run: 'node app.js', url: 'http://localhost:8085' });
  });

  it('plain Node files without package.json: server.mjs and a single script', async () => {
    write('hello.mjs', "console.log('hi');\n");
    expect(await detectProject(tmp)).toMatchObject({ kind: 'cli', stack: ['node'], run: 'node hello.mjs', install: null });
    write('server.mjs', "import http from 'node:http';\nconst port = Number(process.env.PORT ?? 4567);\nhttp.createServer((q, s) => s.end('ok')).listen(port);\n");
    expect(await detectProject(tmp)).toMatchObject({ kind: 'server', run: 'node server.mjs', url: 'http://localhost:4567' });
  });

  it('a server whose port is unknown gets a ready pattern instead of a URL', async () => {
    pkg({ scripts: { start: 'node index.js' }, dependencies: { express: '5' } });
    write('index.js', "const app = require('express')();\napp.listen(process.env.PORT);\n");
    const plan = await detectProject(tmp);
    expect(plan).toMatchObject({ kind: 'server', url: null });
    expect(plan.readyPattern).toMatch(/listening/);
  });
});

describe('detectProject — Python', () => {
  it('Flask: app.py with app.run → python app.py on 5000, install from requirements, pytest when tests exist', async () => {
    write('requirements.txt', 'flask\npytest\n');
    write('app.py', "from flask import Flask\napp = Flask(__name__)\n\nif __name__ == '__main__':\n    app.run(debug=True)\n");
    write('tests/test_app.py', 'def test_ok():\n    assert 1\n');
    const plan = await detectProject(tmp);
    expect(plan).toMatchObject({
      kind: 'server',
      stack: ['python', 'flask'],
      install: 'python -m pip install -r requirements.txt',
      test: 'python -m pytest -q',
      run: 'python app.py',
      url: 'http://localhost:5000',
    });
    expect(plan.sources).toEqual(['requirements.txt', 'app.py']);
    expect(plan.summary).toBe(
      'Python (Flask) · run `python app.py` → http://localhost:5000 · tests `python -m pytest -q` · install `python -m pip install -r requirements.txt`',
    );
  });

  it('Flask port set in the code, and flask run when the module has no app.run', async () => {
    write('app.py', "from flask import Flask\napp = Flask(__name__)\nif __name__ == '__main__':\n    app.run(host='127.0.0.1', port=5050)\n");
    expect((await detectProject(tmp)).url).toBe('http://localhost:5050');
    write('app.py', 'from flask import Flask\napp = Flask(__name__)\n');
    expect(await detectProject(tmp)).toMatchObject({ run: 'python -m flask --app app run --port 5000', url: 'http://localhost:5000' });
  });

  it('FastAPI: uvicorn module:app, or the module\'s own uvicorn.run(port=)', async () => {
    write('pyproject.toml', '[project]\nname = "api"\ndependencies = ["fastapi", "uvicorn"]\n');
    write('main.py', 'from fastapi import FastAPI\napi = FastAPI()\n');
    let plan = await detectProject(tmp);
    expect(plan).toMatchObject({ kind: 'server', stack: ['python', 'fastapi'], run: 'python -m uvicorn main:api --port 8000', url: 'http://localhost:8000', install: 'python -m pip install -e .' });
    write('main.py', "import uvicorn\nfrom fastapi import FastAPI\napp = FastAPI()\nif __name__ == '__main__':\n    uvicorn.run(app, host='127.0.0.1', port=8123)\n");
    plan = await detectProject(tmp);
    expect(plan).toMatchObject({ run: 'python main.py', url: 'http://localhost:8123' });
  });

  it('Streamlit and Django', async () => {
    write('dashboard.py', 'import streamlit as st\nst.title("Hi")\n');
    expect(await detectProject(tmp)).toMatchObject({ kind: 'server', stack: ['python', 'streamlit'], run: 'python -m streamlit run dashboard.py --server.headless true', url: 'http://localhost:8501' });
    fs.rmSync(path.join(tmp, 'dashboard.py'));
    write('manage.py', 'import django\n');
    expect(await detectProject(tmp)).toMatchObject({ kind: 'server', stack: ['python', 'django'], run: 'python manage.py runserver', url: 'http://localhost:8000' });
  });

  it('plain scripts are cli programs: main.py, a single top-level file, a package __main__', async () => {
    write('main.py', "print('hello')\n");
    write('helpers.py', 'X = 1\n');
    expect(await detectProject(tmp)).toMatchObject({ kind: 'cli', stack: ['python'], run: 'python main.py', url: null, test: null });
    fs.rmSync(path.join(tmp, 'main.py'));
    fs.rmSync(path.join(tmp, 'helpers.py'));
    write('greet.py', "print('hi')\n");
    write('test_greet.py', 'def test_x():\n    assert True\n');
    expect(await detectProject(tmp)).toMatchObject({ kind: 'cli', run: 'python greet.py', test: 'python -m pytest -q' });
    fs.rmSync(path.join(tmp, 'greet.py'));
    write('tool/__main__.py', "print('tool')\n");
    expect((await detectProject(tmp)).run).toBe('python -m tool');
  });

  it('http.server scripts are servers with the port from the code', async () => {
    write('serve.py', "from http.server import HTTPServer, SimpleHTTPRequestHandler\nHTTPServer(('', 8800), SimpleHTTPRequestHandler).serve_forever()\n");
    expect(await detectProject(tmp)).toMatchObject({ kind: 'server', run: 'python serve.py', url: 'http://localhost:8800' });
  });
});

describe('detectProject — Go, Rust, static, README', () => {
  it('Go: go run . / go test ./..., a net/http server with its port', async () => {
    write('go.mod', 'module example.com/hello\n\ngo 1.22\n');
    write('main.go', 'package main\nimport "fmt"\nfunc main() { fmt.Println("hi") }\n');
    expect(await detectProject(tmp)).toMatchObject({ kind: 'cli', stack: ['go'], run: 'go run .', test: 'go test ./...', build: 'go build ./...' });
    write('main.go', 'package main\nimport "net/http"\nfunc main() { http.ListenAndServe(":8090", nil) }\n');
    expect(await detectProject(tmp)).toMatchObject({ kind: 'server', url: 'http://localhost:8090' });
  });

  it('Rust: cargo run / cargo test; an axum server', async () => {
    write('Cargo.toml', '[package]\nname = "hello"\nversion = "0.1.0"\n');
    write('src/main.rs', 'fn main() { println!("hi"); }\n');
    expect(await detectProject(tmp)).toMatchObject({ kind: 'cli', stack: ['rust'], run: 'cargo run', test: 'cargo test', build: 'cargo build' });
    write('Cargo.toml', '[package]\nname = "hello"\n\n[dependencies]\naxum = "0.7"\n');
    write('src/main.rs', 'let listener = tokio::net::TcpListener::bind("127.0.0.1:3005").await.unwrap();\naxum::serve(listener, app).await.unwrap();\n');
    expect(await detectProject(tmp)).toMatchObject({ kind: 'server', stack: ['rust', 'axum'], url: 'http://localhost:3005' });
  });

  it('static site: index.html without package.json → its file URL', async () => {
    write('index.html', '<h1>Hi</h1>');
    write('style.css', 'h1{}');
    const plan = await detectProject(tmp);
    expect(plan).toMatchObject({ kind: 'static', run: null, stack: ['static'], url: pathToFileURL(path.join(tmp, 'index.html')).href, sources: ['index.html'] });
    expect(plan.summary).toContain('Static site · open `index.html`');
  });

  it('README fallback: a fenced command under a run heading, with the URL near it', async () => {
    write(
      'README.md',
      [
        '# Desk',
        '',
        '## Install',
        '```',
        'npm install',
        '```',
        '',
        '## Running',
        '```bash',
        '$ node bin/desk.mjs --live',
        '```',
        'Then open http://127.0.0.1:8787/ in the browser.',
      ].join('\n'),
    );
    write('bin/desk.mjs', 'console.log(1)');
    const plan = await detectProject(tmp);
    expect(plan).toMatchObject({ kind: 'server', run: 'node bin/desk.mjs --live', url: 'http://127.0.0.1:8787/', stack: ['node'], sources: ['README.md'] });
  });

  it('README fallback keeps the stack\'s install / tests; inline `code` on a "start" line works too', async () => {
    write('requirements.txt', 'requests\n');
    write('src/pkg/core.py', 'X = 1\n');
    write('README.md', 'Start the bot with `python -m pkg.bot` and stop it with Ctrl+C.\n');
    const plan = await detectProject(tmp);
    expect(plan).toMatchObject({ kind: 'cli', run: 'python -m pkg.bot', install: 'python -m pip install -r requirements.txt', stack: ['python'] });
    expect(plan.sources).toEqual(['requirements.txt', 'README.md']);
  });

  it('readmeRunCommand ignores install / test lines and prefers run sections', () => {
    expect(readmeRunCommand('```\npip install -r requirements.txt\npython -m pytest\n```')).toBeNull();
    expect(readmeRunCommand('```\nnpm start\n```\n## Usage\n```\nnpm run dev\n```')?.command).toBe('npm run dev');
    expect(readmeRunCommand('## Quick start\n\n    python app.py\n')?.command).toBe('python app.py');
  });
});

describe('helpers', () => {
  it('ports, URLs, server commands', () => {
    expect(portFromCommand('vite --port 4000')).toBe(4000);
    expect(portFromCommand('python manage.py runserver 0.0.0.0:8081')).toBe(8081);
    expect(portFromCommand('streamlit run app.py --server.port 8600')).toBe(8600);
    expect(portFromCommand('python main.py')).toBeNull();
    expect(portFromCode('const PORT = process.env.PORT ?? 3001;')).toBe(3001);
    expect(portFromCode('port = int(os.environ.get("PORT", 5001))')).toBe(5001);
    expect(portFromCode('server.listen(4000)')).toBe(4000);
    expect(portFromCode('print(1)')).toBeNull();
    expect(localUrlIn('  ➜  Local:   http://localhost:5174/\n')).toBe('http://localhost:5174/');
    expect(localUrlIn('Running on http://0.0.0.0:5000.')).toBe('http://localhost:5000');
    expect(looksLikeServerCommand('npm run dev')).toBe(true);
    expect(looksLikeServerCommand('python -m uvicorn main:app')).toBe(true);
    expect(looksLikeServerCommand('python main.py')).toBe(false);
  });

  it('sanitizeRunPlan keeps valid plans only', () => {
    expect(sanitizeRunPlan(null)).toBeNull();
    expect(sanitizeRunPlan({ kind: 'weird', summary: 'x' })).toBeNull();
    expect(sanitizeRunPlan({ kind: 'cli', summary: 'Python · run `python main.py`', run: 'python main.py', stack: ['python', 3], sources: 'x' })).toEqual({
      kind: 'cli',
      stack: ['python'],
      install: null,
      build: null,
      test: null,
      run: 'python main.py',
      url: null,
      readyPattern: null,
      sources: [],
      summary: 'Python · run `python main.py`',
    });
  });

  it('folder slugs: ascii, ≤ 40 characters, lead words of a goal dropped', () => {
    expect(folderSlug('Snake Game!')).toBe('snake-game');
    expect(folderSlug('Café Größe Ølbryggeri')).toBe('cafe-grosse-olbryggeri');
    expect(folderSlug('Räksmörgås på Åland')).toBe('raksmorgas-pa-aland');
    expect(folderSlug('../../etc/passwd')).toBe('etc-passwd');
    expect(folderSlug('!!!')).toBe('');
    expect(folderSlug('con')).toBe('con-project');
    const long = folderSlug('a very long project name that keeps going and going forever');
    expect(long.length).toBeLessThanOrEqual(40);
    expect(long).toBe('a-very-long-project-name-that-keeps');
    expect(goalFolderSlug('Build a todo app with tags and due dates\nIt should be dark')).toBe('todo-app-with-tags-and');
    expect(goalFolderSlug('I want to create a simple snake game')).toBe('snake-game');
  });
});

describe('heuristicSuggestion uses the detection', () => {
  it('a Flask app gets the app start command, URL and http + browser checks', async () => {
    write('requirements.txt', 'flask\n');
    write('app.py', "from flask import Flask\napp = Flask(__name__)\n@app.route('/')\ndef home():\n    return 'hi'\nif __name__ == '__main__':\n    app.run()\n");
    const s = heuristicSuggestion(await inspectWorkspace(tmp), 'A tiny greeting site');
    expect(s.appStartCommand).toBe('python app.py');
    expect(s.appUrl).toBe('http://localhost:5000');
    expect(s.appReadyPattern).toBe('/Running on/i');
    expect(s.checks.map((c) => [c.kind, c.url ?? ''])).toEqual([
      ['http', '{appUrl}/'],
      ['browser', '{appUrl}/'],
      ['judge', ''],
    ]);
  });

  it('a plain Node http server gets app checks; a cli program does not', async () => {
    write('server.js', "require('http').createServer((q, s) => s.end('ok')).listen(8099);\n");
    let s = heuristicSuggestion(await inspectWorkspace(tmp), 'Greeting server');
    expect(s).toMatchObject({ appStartCommand: 'node server.js', appUrl: 'http://localhost:8099' });
    fs.rmSync(path.join(tmp, 'server.js'));
    write('main.py', "print('hello')\n");
    s = heuristicSuggestion(await inspectWorkspace(tmp), 'Prints hello');
    expect(s.appStartCommand).toBeNull();
    expect(s.checks.map((c) => c.kind)).toEqual(['judge']);
  });
});
