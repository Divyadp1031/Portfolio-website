
const toggle = document.getElementById("neurochat-toggle");
const chatWindow = document.getElementById("neurochat-window");
const closeButton = document.getElementById("neurochat-close");
const form = document.getElementById("neurochat-form");
const input = document.getElementById("neurochat-input");
const messages = document.getElementById("neurochat-messages");

toggle.addEventListener("click", () => {
  chatWindow.classList.toggle("neurochat-hidden");
});

closeButton.addEventListener("click", () => {
  chatWindow.classList.add("neurochat-hidden");
});

function addMessage(text, sender) {
  const message = document.createElement("div");
  message.className =
    sender === "user"
      ? "neurochat-user-message"
      : "neurochat-bot-message";

  // Use textContent to display text safely.
  message.textContent = text;
  messages.appendChild(message);
  messages.scrollTop = messages.scrollHeight;

  return message;
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();

  const question = input.value.trim();
  if (!question) return;

  addMessage(question, "user");
  input.value = "";
  input.disabled = true;

  const loadingMessage = addMessage("Thinking...", "bot");

  try {
    const response = await fetch("http://127.0.0.1:8000/chat", {
      method: "POST",
      headers: {
        "Content-Type": "application/json"
      },
      body: JSON.stringify({ message: question })
    });

    if (!response.ok) {
      throw new Error(`API returned ${response.status}`);
    }

    const data = await response.json();
    loadingMessage.textContent = data.reply;
  } catch (error) {
    console.error("NeuroChat error:", error);
    loadingMessage.textContent =
      "I couldn't connect to NeuroChat. Please check whether the backend is running.";
  } finally {
    input.disabled = false;
    input.focus();
    messages.scrollTop = messages.scrollHeight;
  }
});
