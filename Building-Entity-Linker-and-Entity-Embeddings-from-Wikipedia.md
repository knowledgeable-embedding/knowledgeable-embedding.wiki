## Downloading Wikipedia and Wikidata

```bash
# Directory to store Wikipedia data
WIKIPEDIA_DATA_DIR="data/wikipedia"

# Directory to store Wikidata data
WIKIDATA_DATA_DIR="data/wikidata"

# Download the latest Wikipedia and Wikidata dumps
mkdir -p ${WIKIPEDIA_DATA_DIR}
wget -P ${WIKIPEDIA_DATA_DIR} https://dumps.wikimedia.org/enwiki/latest/enwiki-latest-pages-articles-multistream.xml.bz2
mkdir -p ${WIKIDATA_DATA_DIR}
wget -P ${WIKIDATA_DATA_DIR} https://dumps.wikimedia.org/wikidatawiki/entities/latest-all.json.bz2
```

## Preprocessing Wikipedia and Wikidata

```bash
# Maximum number of worker processes
MAX_WORKERS=8

# Download the latest Wikipedia and Wikidata dumps
mkdir -p ${WIKIPEDIA_DATA_DIR}
wget -P ${WIKIPEDIA_DATA_DIR} https://dumps.wikimedia.org/enwiki/latest/enwiki-latest-pages-articles-multistream.xml.bz2
mkdir -p ${WIKIDATA_DATA_DIR}
wget -P ${WIKIDATA_DATA_DIR} https://dumps.wikimedia.org/wikidatawiki/entities/latest-all.json.bz2

# Extract redirect mappings from Wikipedia
python scripts/wikipedia/extract_wikipedia_redirects.py \
  --dump_file ${WIKIPEDIA_DATA_DIR}/enwiki-latest-pages-articles-multistream.xml.bz2 \
  --output_file ${WIKIPEDIA_DATA_DIR}/redirects.tsv

# Extract entity IDs from Wikidata
python scripts/wikidata/extract_wikidata_ids.py \
  --dump_file ${WIKIDATA_DATA_DIR}/latest-all.json.bz2 \
  --output_dir ${WIKIDATA_DATA_DIR} \
  --languages en \
  --max_workers ${MAX_WORKERS}

# Build the preprocessed version of the Wikipedia dataset
# The --treat_first_bold_text_as_link option enables a heuristic that treats
# the first bolded text in a Wikipedia article as a link to the article's entity.
python scripts/wikipedia/preprocess.py \
  --dump_file ${WIKIPEDIA_DATA_DIR}/enwiki-latest-pages-articles-multistream.xml.bz2 \
  --redirect_file  ${WIKIPEDIA_DATA_DIR}/redirects.tsv \
  --wikidata_id_file ${WIKIDATA_DATA_DIR}/en-wikidata-ids.tsv \
  --output_dir ${WIKIPEDIA_DATA_DIR}/preprocessed \
  --max_workers ${MAX_WORKERS} \
  --treat_first_bold_text_as_link

# Build a reverse index of entities from the preprocessed dataset
python scripts/build_entity_reverse_index.py \
  --preprocessed_dataset_dir ${WIKIPEDIA_DATA_DIR}/preprocessed \
  --output_file ${WIKIPEDIA_DATA_DIR}/entity_reverse_index.marisa 
```

## Building Entity Vocabulary

```bash
# Minimum number of hyperlinks required for an entity to be included in the vocabulary
MIN_ENTITY_COUNT=1

python scripts/build_entity_vocab.py \
  --preprocessed_dataset_dir ${WIKIPEDIA_DATA_DIR}/preprocessed \
  --entity_reverse_index_file ${WIKIPEDIA_DATA_DIR}/entity_reverse_index.marisa \
  --output_file ${WIKIPEDIA_DATA_DIR}/entity_vocab.tsv \
  --min_count ${MIN_ENTITY_COUNT}
```

## Building Dictionary-based Entity Linker

```bash
# Directory to store the entity linker
ENTITY_LINKER_DIR="data/entity_linker"

# Maximum character length of entity names
MAX_MENTION_LENGTH=100

# Exclude an entity name from the dictionary if its link probability
# (probability that the name appears as a hyperlink in Wikipedia)
# is below this threshold
MIN_LINK_PROB=0.05

# Exclude an entity as a candidate referent of an entity name
# if its prior probability (probability that the name refers to
# the entity) is below this threshold
MIN_PRIOR_PROB=0.3

# Build the dictionary-based entity linker
python scripts/build_dictionary_entity_linker.py \
  --preprocessed_dataset_dir ${WIKIPEDIA_DATA_DIR}/preprocessed \
  --wikidata_id_file ${WIKIDATA_DATA_DIR}/en-wikidata-ids.tsv \
  --output_dir ${ENTITY_LINKER_DIR} \
  --max_mention_length ${MAX_MENTION_LENGTH} \
  --min_link_prob ${MIN_LINK_PROB} \
  --min_prior_prob ${MIN_PRIOR_PROB} \
  --max_workers ${MAX_WORKERS}
```

## Computing Entity Embeddings

```bash
# Directory to store entity embeddings
ENTITY_EMBEDDING_DIR="data/entity_embeddings"

# Hugging Face model name used to compute entity embeddings
BASE_MODEL_NAME="bert-base-uncased"

# Number of GPUs used to compute entity embeddings
NUM_GPUS=4

# Maximum number of examples per entity used to compute embeddings
MAX_EXAMPLES=128

# Build the entity embeddings
accelerate launch \
  --num_processes ${NUM_GPUS} \
  scripts/compute_entity_embeddings.py \
  --preprocessed_dataset_dir ${WIKIPEDIA_DATA_DIR}/preprocessed \
  --entity_reverse_index_file ${WIKIPEDIA_DATA_DIR}/entity_reverse_index.marisa \
  --model_name_or_path ${BASE_MODEL_NAME} \
  --output_dir ${ENTITY_EMBEDDING_DIR} \
  --max_workers ${MAX_WORKERS} \
  --max_examples ${MAX_EXAMPLES} \
  --min_count ${MIN_ENTITY_COUNT}
```