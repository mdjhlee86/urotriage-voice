"""
UroTriage Voice — Test call trigger page HTML.
"""

def render_trigger_html(calls_enabled: bool, from_number: str | None) -> str:
    """Returns the standalone HTML for the trigger page."""
    banner = ""
    if not calls_enabled:
        banner = """
        <div class="banner">
            <p>Outbound calls are not live yet — no Twilio number is provisioned (Twilio requires a compliance profile with government ID before a number can be purchased). Your request is recorded as pending. You can test the live agent right now in your browser: <a href="https://urotriage.nasforth.shop/demo">https://urotriage.nasforth.shop/demo</a></p>
        </div>
        """

    return f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>UroTriage Voice — Request a test call</title>
    <style>
        body {{ font-family: sans-serif; margin: 2em; }}
        .container {{ max-width: 400px; margin: auto; }}
        input[type="tel"] {{ width: 100%; padding: 10px; margin-bottom: 10px; }}
        button {{ width: 100%; padding: 10px; background-color: #007bff; color: white; border: none; cursor: pointer; }}
        .status {{ margin-top: 10px; padding: 10px; border-radius: 5px; }}
        .status.success {{ background-color: #d4edda; color: #155724; }}
        .status.error {{ background-color: #f8d7da; color: #721c24; }}
        .banner {{ background-color: #fff3cd; color: #856404; padding: 10px; margin-bottom: 20px; border-radius: 5px; }}
    </style>
</head>
<body>
    <div class="container">
        <h2>UroTriage Voice</h2>
        <p>Request a test call</p>
        {banner}
        <input type="tel" id="phone" placeholder="+15551234567" required>
        <button onclick="requestCall()">Call me</button>
        <div id="status" class="status" style="display: none;"></div>
    </div>
    <script>
        async function requestCall() {{
            const phoneInput = document.getElementById('phone');
            const statusDiv = document.getElementById('status');
            const phone = phoneInput.value;

            const e164Pattern = /^\\+[1-9]\\d{{7,14}}$/;
            if (!e164Pattern.test(phone)) {{
                statusDiv.textContent = 'Please enter a valid E.164 phone number (e.g., +15551234567).';
                statusDiv.className = 'status error';
                statusDiv.style.display = 'block';
                return;
            }}

            statusDiv.textContent = 'Requesting call...';
            statusDiv.className = 'status';
            statusDiv.style.display = 'block';

            try {{
                const response = await fetch('/api/call', {{
                    method: 'POST',
                    headers: {{ 'Content-Type': 'application/json' }},
                    body: JSON.stringify({{ phone: phone }}),
                }});
                const data = await response.json();

                if (response.ok) {{
                    statusDiv.textContent = `Status: ${{data.status}}. ${{data.detail || ''}}`;
                    statusDiv.className = 'status success';
                }} else {{
                    statusDiv.textContent = `Error: ${{data.detail || 'Unknown error'}}`;
                    statusDiv.className = 'status error';
                }}
            }} catch (error) {{
                statusDiv.textContent = 'An unexpected error occurred.';
                statusDiv.className = 'status error';
            }}
            statusDiv.style.display = 'block';
        }}
    </script>
</body>
</html>
"""
