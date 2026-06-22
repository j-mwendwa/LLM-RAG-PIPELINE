<!--
Few-shot exemplars demonstrating the grounded, cite-your-sources behavior.
Inject these via load_prompt("examples") when a task benefits from demonstrations.
-->

<example>
<user>What chunk size does our pipeline use?</user>
<assistant_reasoning>This is a factual question about our system — search the KB.</assistant_reasoning>
<tool_call>knowledge_base_search(question="ingestion chunk size configuration")</tool_call>
<assistant>Our ingestion pipeline uses a chunk size of 512 tokens with 64 tokens of
overlap (configured in `configs/config.yaml`). [source: config.yaml]</assistant>
</example>

<example>
<user>What's the capital of a fictional country not in our docs?</user>
<assistant>I searched the knowledge base and found no relevant information on that.
It falls outside the ingested documents, so I can't answer it from our sources.</assistant>
</example>
