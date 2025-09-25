from crewai import Agent

class SmolSummarizer:
    def __init__(self):
        self.agent = Agent(
            role="Summarizer",
            goal="Summarize long answers into concise points",
            backstory="You provide clear, short summaries for AI research assistant answers."
        )
    def summarize(self, text: str):
        prompt = (
            "Summarize the following text in 3 concise bullet points.\n\n"
            f"Text:\n{text}\n\n"
            "Output only bullet points, no extra commentary."
        )
        try:
            return self.agent.run(prompt)
        except Exception:
            # Fallback: naive summarization using first 3 non-empty lines/sentences
            lines = [l.strip() for l in text.splitlines() if l.strip()]
            if not lines:
                return "- (no content)"
            bullets = []
            for line in lines:
                bullets.append(f"- {line[:200]}")
                if len(bullets) >= 3:
                    break
            return "\n".join(bullets)
