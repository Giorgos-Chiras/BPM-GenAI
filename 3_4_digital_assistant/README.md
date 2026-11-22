# BPM-GenAI digital assistant

A simple React application using TypeScript and Vite, with a ChatGPT-style chat interface.

## Development

Use Node.js 22.12+ or 24+ and npm. From the project root:

```sh
cd 3_4_digital_assistant
npm install
npm run dev
```

Open the local URL printed by Vite. Edit `src/App.tsx` to change the page;
changes appear automatically during development.

## Commands

- `npm run dev` starts the development server.
- `npm run build` checks TypeScript and creates the production build in `dist/`.
- `npm run typecheck` checks TypeScript without building.
- `npm run preview` serves the production build locally after building.
- `npm run lint` checks the source with Oxlint.

## Python API

In a separate terminal, activate your Python virtual environment. From the project
root, install the Python dependencies and start the API:

```sh
python -m pip install -r requirements.txt
python -m uvicorn digital_assistant:app --app-dir 3_4_digital_assistant --reload
```

Set your OpenAI key in `.env` at the project root before starting the API.

```dotenv
OPENAI_API_KEY=your_openai_api_key
```

This loads the app directly from `digital_assistant.py`. The API provides
`POST /api/chat`; interactive documentation is available at
<http://127.0.0.1:8000/docs>. It calls OpenAI when a message is sent.
The key stays on the Python server.

The Vite development and preview servers forward `/api` requests to
`http://127.0.0.1:8000`. Keep both the Python API and Vite running. Restart Vite
after changing its proxy configuration. For production hosting, route `/api` to
the Python API on the same origin as the frontend.

## Chat

Send a message with Enter or the send button. Use Shift + Enter for a new line.
Press **New Chat** to clear all messages and the draft, stop waiting for any pending reply,
and start over. There is no sidebar or saved conversation history.
Use the copy button below an assistant response to copy its text.
Assistant replies render Markdown (bold, headings, lists, links, tables, and code)
and LaTeX math: `$\rightarrow$` for inline math or `$$...$$` for display math.
User messages remain plain text; copying a reply preserves its original Markdown.

The Python API uploads the claims CSV to OpenAI and sends the latest user message
to `gpt-6.2-astra` with that file attached. Each question needs its own context.
Uploaded files expire after one hour. Refreshing the page clears the conversation.
Errors appear above the composer. **Retry** resends the question without adding
a duplicate message. OpenAI may continue processing after the browser stops waiting.

## API tests

From the project root, run:

```sh
python -m unittest discover -s 3_4_digital_assistant -p "test_*.py"
```

These tests use a mock OpenAI client and run locally.
