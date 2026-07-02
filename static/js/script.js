document.addEventListener('DOMContentLoaded', () => {
    const chatHistory = document.getElementById('chat-history');
    const userInput = document.getElementById('user-input');
    const sendBtn = document.getElementById('send-btn');
    const metricsContent = document.getElementById('metrics-content');
    const citationsContent = document.getElementById('citations-content');

    // Auto-resize textarea
    userInput.addEventListener('input', () => {
        userInput.style.height = 'auto';
        userInput.style.height = userInput.scrollHeight + 'px';
    });

    // Handle Send Click
    sendBtn.addEventListener('click', sendMessage);

    // Handle Enter Key
    userInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            sendMessage();
        }
    });

    async function sendMessage() {
        if (sendBtn.disabled) return;
        const question = userInput.value.trim();
        if (!question) return;

        // Disable UI
        setLoading(true);

        // Clear input
        userInput.value = '';
        userInput.style.height = 'auto';

        // Add user message to UI
        appendMessage('user', question);

        // Add typing indicator
        const typingId = addTypingIndicator();

        try {
            const response = await fetch('/api/chat', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ question })
            });

            const data = await response.json();
            
            // Remove typing indicator
            removeTypingIndicator(typingId);

            if (data.error) {
                appendMessage('bot', `Error: ${data.error}`);
            } else {
                appendMessage('bot', data.answer);
                updateMetrics(data.metadata);
                updateCitations(data.citations);
            }
        } catch (error) {
            removeTypingIndicator(typingId);
            appendMessage('bot', `Connection failed: ${error.message}`);
        } finally {
            // Re-enable UI
            setLoading(false);
        }
    }

    function setLoading(isLoading) {
        sendBtn.disabled = isLoading;
        userInput.disabled = isLoading;
        sendBtn.style.opacity = isLoading ? '0.5' : '1';
        sendBtn.style.cursor = isLoading ? 'not-allowed' : 'pointer';
        if (!isLoading) {
            userInput.focus();
        }
    }

    function appendMessage(role, text) {
        const div = document.createElement('div');
        div.className = `message ${role}`;
        div.innerHTML = `<div class="msg-bubble">${text}</div>`;
        chatHistory.appendChild(div);
        chatHistory.scrollTop = chatHistory.scrollHeight;
    }

    function addTypingIndicator() {
        const id = 'typing-' + Date.now();
        const div = document.createElement('div');
        div.className = 'message bot typing';
        div.id = id;
        div.innerHTML = `
            <div class="typing-indicator">
                <span></span><span></span><span></span>
            </div>
        `;
        chatHistory.appendChild(div);
        chatHistory.scrollTop = chatHistory.scrollHeight;
        return id;
    }

    function removeTypingIndicator(id) {
        const el = document.getElementById(id);
        if (el) el.remove();
    }

    function updateMetrics(metadata) {
        if (!metadata) return;

        const precision = metadata.retrieval_precision || 0;
        const confidence = metadata.confidence_score || 0;
        const accuracy = metadata.is_accurate ? 'High' : 'Low/Partial';
        const reasoning = metadata.reasoning || 'N/A';

        metricsContent.innerHTML = `
            <div class="metric-card">
                <div class="metric-header">
                    <span><i class="fas fa-bullseye"></i> Retrieval Precision</span>
                    <span>${precision}%</span>
                </div>
                <div class="progress-bar">
                    <div class="progress-fill" style="width: ${precision}%"></div>
                </div>
            </div>
            
            <div class="metric-card">
                <div class="metric-header">
                    <span><i class="fas fa-shield-alt"></i> LLM Confidence</span>
                    <span>${confidence}%</span>
                </div>
                <div class="progress-bar">
                    <div class="progress-fill" style="width: ${confidence}%"></div>
                </div>
            </div>

            <div class="metric-card">
                <div class="metric-header">
                    <span><i class="fas fa-check-circle"></i> Accuracy Estimate</span>
                    <span>${accuracy}</span>
                </div>
            </div>

            <div class="reasoning-box">
                <b><i class="fas fa-brain"></i> AI Reasoning:</b><br>${reasoning}
            </div>
        `;
    }

    function updateCitations(citations) {
        if (!citations || citations.length === 0) {
            citationsContent.innerHTML = '<div class="empty-citations"><p>No citations found</p></div>';
            return;
        }

        citationsContent.innerHTML = citations.map(c => {
            const [file, page] = c.split(', ');
            return `
                <div class="citation-item">
                    <i class="fas fa-file-pdf"></i> <b>${file.replace('Source: ', '')}</b><br>
                    <small>${page}</small>
                </div>
            `;
        }).join('');
    }
});
