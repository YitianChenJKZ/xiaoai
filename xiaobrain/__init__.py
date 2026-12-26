"""xiaobrain: let a Xiaomi AI speaker answer with Claude or OpenAI models.

The speaker itself is not modified. A small always-on service (meant for a cloud
host, so nothing extra runs at home) watches the speaker's conversation through
the Xiaomi cloud, answers with an LLM that has uploaded context and long-term
memory, and speaks the answer back through the speaker.
"""
