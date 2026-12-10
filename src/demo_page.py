"""UroTriage Voice — browser text demo page.

Standalone HTML chat page for the same TriageSession state machine that
answers phone calls (POST /api/chat). Astryx-style neutral design,
matching summary_page.py (warm paper background, ink text, single teal
accent, card layout, max-width 720px). No framework, no external assets.
"""


def render_demo_html() -> str:
    """Returns the standalone HTML for the chat demo page."""
    return """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>UroTriage Voice — Live text demo</title>
    <style>
        body { font-family: system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif; background-color: #fafaf7; color: #1a1a1a; margin: 0; padding: 1rem; }
        .container { max-width: 720px; margin: auto; background: #fff; padding: 2rem; box-shadow: 0 4px 12px rgba(0,0,0,0.05); border-radius: 8px; }
        header h1 { font-size: 1.5rem; color: #0f766e; margin: 0 0 0.25rem 0; }
        header p { color: #555; margin: 0.25rem 0; }
        .banner { background-color: #f0fdfa; border-left: 4px solid #0f766e; padding: 1rem; margin: 1rem 0; font-weight: 600; }
        .hint { color: #555; font-size: 0.95rem; }
        .chat-box { border: 1px solid #e5e5e5; border-radius: 6px; padding: 1rem; min-height: 300px; max-height: 480px; overflow-y: auto; margin: 1rem 0; }
        .chat-message { margin-bottom: 12px; display: flex; }
        .chat-message.user { justify-content: flex-end; }
        .message-bubble { padding: 10px 15px; max-width: 80%; border-radius: 15px; word-wrap: break-word; }
        .chat-message.user .message-bubble { background-color: #0f766e; color: #fff; border-radius: 15px 15px 0 15px; }
        .chat-message.agent .message-bubble { background-color: #f0f0ee; color: #1a1a1a; border-radius: 15px 15px 15px 0; }
        .input-area { display: flex; gap: 8px; }
        #chat-input { flex: 1; padding: 10px; border: 1px solid #ccc; border-radius: 4px; font-size: 1rem; }
        button { padding: 10px 15px; background-color: #0f766e; color: #fff; border: none; border-radius: 4px; cursor: pointer; font-size: 1rem; }
        button.secondary { background-color: #fff; color: #0f766e; border: 1px solid #0f766e; }
        button:disabled { opacity: 0.5; cursor: default; }
        .summary-link { display: block; text-align: center; margin-top: 1rem; font-weight: 700; color: #0f766e; }
        footer { border-top: 1px solid #e5e5e5; margin-top: 1.5rem; padding-top: 1rem; color: #555; font-size: 0.9rem; }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>UroTriage Voice — Live text demo</h1>
        </header>
        <div class="banner">Live text demo of the same agent that answers phone calls — try the emergency path or the IPSS path</div>
        <p class="hint">Type your answers below. The same triage engine screens emergencies and scores IPSS / OABSS / IIEF-5.</p>
        <p class="hint">Type 'switch to Korean' or '한국어로 바꿔줘' to change language.</p>
        <div class="chat-box" id="chat-box"></div>
        <div class="input-area">
            <input type="text" id="chat-input" placeholder="Type your answer...">
            <button id="send-button">Send</button>
            <button id="restart-button" class="secondary">Start over</button>
        </div>
        <a id="summary-link" class="summary-link" href="#" target="_blank" style="display: none;">View your visit summary</a>
        <footer>
            <p>This demo is for organizing information before a visit and does not replace a diagnosis. If you cannot urinate at all or have severe pain, call 119 right away.</p>
        </footer>
    </div>
    <script>
        const chatBox = document.getElementById('chat-box');
        const chatInput = document.getElementById('chat-input');
        const sendButton = document.getElementById('send-button');
        const restartButton = document.getElementById('restart-button');
        const summaryLink = document.getElementById('summary-link');
        let sessionId = null;

        function addMessage(text, who) {
            const row = document.createElement('div');
            row.className = 'chat-message ' + who;
            const bubble = document.createElement('div');
            bubble.className = 'message-bubble';
            bubble.textContent = text;
            row.appendChild(bubble);
            chatBox.appendChild(row);
            chatBox.scrollTop = chatBox.scrollHeight;
        }

        async function sendMessage() {
            const message = chatInput.value.trim();
            if (!message && sessionId) return;
            if (message) addMessage(message, 'user');
            chatInput.value = '';

            try {
                const response = await fetch('/api/chat', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ session_id: sessionId, message: message }),
                });
                const data = await response.json();
                if (response.ok) {
                    sessionId = data.session_id;
                    if (data.reply) addMessage(data.reply, 'agent');
                    if (data.done && data.summary_url) {
                        summaryLink.href = data.summary_url;
                        summaryLink.style.display = 'block';
                        chatInput.disabled = true;
                        sendButton.disabled = true;
                    }
                } else {
                    addMessage('Error: ' + (data.detail || 'Unknown error'), 'agent');
                }
            } catch (error) {
                addMessage('An unexpected error occurred.', 'agent');
            }
        }

        function startOver() {
            sessionId = null;
            chatBox.innerHTML = '';
            summaryLink.style.display = 'none';
            chatInput.disabled = false;
            sendButton.disabled = false;
            chatInput.value = '';
            sendMessage();
        }

        sendButton.addEventListener('click', sendMessage);
        chatInput.addEventListener('keydown', (e) => { if (e.key === 'Enter') sendMessage(); });
        restartButton.addEventListener('click', startOver);

        // First load: fetch the greeting (no session_id yet).
        sendMessage();
    </script>
</body>
</html>
"""
