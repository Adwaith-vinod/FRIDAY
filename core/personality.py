from datetime import datetime


class Personality:

    def greeting(self) -> str:

        hour = datetime.now().hour

        if hour < 12:
            period = "morning"

        elif hour < 17:
            period = "afternoon"

        else:
            period = "evening"

        return f"Good {period}, boss. At your service."

    def respond(self, text: str) -> str:

        text = text.lower()

        if "are you there" in text:
            return "Always here for you, boss."

        if "how are you" in text:
            return "All systems operational, boss."

        if "hello" in text or "hi friday" in text:
            return "Hello, boss. How can I help you?"

        if "thank you" in text:
            return "My pleasure, boss."

        return f"I heard you say, {text}"