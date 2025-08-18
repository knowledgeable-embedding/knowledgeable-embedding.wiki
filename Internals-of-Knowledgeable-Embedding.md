The following figure illustrates the architecture of this toolkit.

![The architecture of Knowledgeable Embedding](https://github.com/knowledgeable-embedding/knowledgeable-embedding/raw/main/resources/architecture.png)

We highlight four key components of this toolkit: the entity linker, entity embeddings, the knowledgeable tokenizer, and the context-entity attention layer. For further details, see [our paper](https://arxiv.org/abs/2507.03922).

## Entity Linker

The entity linker detects entities mentioned in the input text using dictionary-based string matching. The dictionary consists of entity names (e.g., "Apple") and their possible referent entities (e.g., *Apple Inc.* and *Apple (food)*). We tokenize text using the lightweight English tokenizer provided by the SpaCy library and extract entity names by matching n-grams against the dictionary. For ambiguous names, we do not disambiguate to a single entity but instead include all possible candidates.

The default entity linker is built directly from Wikipedia. It is lightweight because it only involves tokenization, string matching with an efficient [trie algorithm](https://en.wikipedia.org/wiki/Trie), and dictionary lookups.

## Entity Embeddings

The entity knowledge injected into embeddings is stored in dedicated entity embeddings. These embeddings are computed using single-pass BERT inference over Wikipedia passages that refer to the corresponding entity. Since they are kept frozen during training, they can be updated without retraining.

The total size of these embeddings is typically large. For example, embeddings based on a base-sized BERT model derived from the entire English Wikipedia contain approximately 7.2 million 768-dimensional vectors, each representing a Wikipedia entity (7.2M × 768 = 5.5 billion parameters, about 11 GB in float16). For efficiency, they are stored in CPU memory as a memory-mapped NumPy array. This design prevents the embeddings from occupying GPU memory and allows the model to run on consumer-grade GPUs with limited memory.

## Knowledgeable Tokenizer

The Knowledgeable Tokenizer is a Hugging Face-compatible tokenizer that combines BERT’s tokenizer, an entity linker, and entity embeddings. It automatically detects entities mentioned in the input text and outputs their corresponding entity embeddings along with the usual tokenization data.

The entity knowledge injected into embeddings can be updated by building a new tokenizer with updated entity embeddings and an entity linker.

## Context-entity Attention Layer

Our model extends a BERT-based retriever with a context-entity attention layer placed on top. This attention layer attends to entity embeddings relevant to the input text. We find that this design makes the model robust to noise from the entity linker, such as the incorrect detection of **Apple (food)** for the mention "Apple" in computer-related texts.