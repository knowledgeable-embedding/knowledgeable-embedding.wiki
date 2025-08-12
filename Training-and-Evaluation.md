The training and evaluation of KPR also depend on the preprocessed data generated in the [Building Entity Linker and Entity Embeddings from Wikipedia](https://github.com/knowledgeable-embedding/knowledgeable-embedding/wiki/Building-Entity-Linker-and-Entity-Embeddings-from-Wikipedia) page.

## Preprocessing Datasets

```bash
# Directory to store Wikipedia QA data
WIKIPEDIA_QA_DATA_DIR=data/wikipedia_qa

# Download the Wikipedia QA datasets
bash scripts/wikipedia_qa/download.sh

# Build training datasets and preprocess training queries for
# the Natural Questions, TriviaQA, WebQuestions, and CuratedTREC datasets
for dataset_name in "nq" "trivia" "webquestions" "curatedtrec"; do
  # Build training dataset
  python scripts/wikipedia_qa/build_training_dataset.py \
    --dataset_file ${WIKIPEDIA_QA_DATA_DIR}/biencoder-${dataset_name}-train.json \
    --output_dir ${WIKIPEDIA_QA_DATA_DIR}/train_${dataset_name} \
    --top_positive_only

  # Preprocess training queries
  python scripts/wikipedia_qa/preprocess_queries.py \
    --dataset_file ${WIKIPEDIA_QA_DATA_DIR}/biencoder-${dataset_name}-train.json \
    --output_dir ${WIKIPEDIA_QA_DATA_DIR}/queries_${dataset_name}_train
done

# Preprocess test queries for the Natural Questions and TriviaQA datasets
for dataset_name in "nq" "trivia"; do
  python scripts/wikipedia_qa/preprocess_test_queries.py \
    --dataset_file ${WIKIPEDIA_QA_DATA_DIR}/${dataset_name}-test.qa.csv \
    --output_dir ${WIKIPEDIA_QA_DATA_DIR}/queries_${dataset_name}_test
done

# Preprocess queries for the EntityQuestions test set
python scripts/wikipedia_qa/preprocess_entity_questions.py \
  --dataset_dir ${WIKIPEDIA_QA_DATA_DIR}/entity_questions/test \
  --output_dir ${WIKIPEDIA_QA_DATA_DIR}/queries_entity_questions_test

# Preprocess passages from the Wikipedia corpus
python scripts/wikipedia_qa/preprocess_passages.py \
  --passages_file ${WIKIPEDIA_QA_DATA_DIR}/psgs_w100.tsv \
  --output_dir ${WIKIPEDIA_QA_DATA_DIR}/passages
```

## Annotating Entities and Tokenizing Datasets

```bash
# Directory to store Wikipedia data
WIKIPEDIA_DATA_DIR="data/wikipedia"

# Directory to store the entity linker
ENTITY_LINKER_DIR="data/entity_linker"

# Hugging Face model name used as the base model
BASE_MODEL_NAME="bert-base-uncased"

# Annotate entities and tokenize training queries for each dataset
for dataset_name in "nq" "trivia" "webquestions" "curatedtrec"; do
  # Annotate entities in the training queries
  python scripts/annotate_entities.py \
    --dataset_dir ${WIKIPEDIA_QA_DATA_DIR}/queries_${dataset_name}_train \
    --output_dir ${WIKIPEDIA_QA_DATA_DIR}/annotated/queries_${dataset_name}_train \
    --entity_linker dictionary \
    --dictionary_path ${ENTITY_LINKER_DIR}

  # Tokenize annotated training queries
  python scripts/tokenize_dataset.py \
    --preprocessed_dataset_dir ${WIKIPEDIA_QA_DATA_DIR}/annotated/queries_${dataset_name}_train \
    --output_dir ${WIKIPEDIA_QA_DATA_DIR}/tokenized/queries_${dataset_name}_train \
    --model_name_or_path ${BASE_MODEL_NAME} \
    --entity_vocab_file ${WIKIPEDIA_DATA_DIR}/entity_vocab.tsv
done

# Annotate entities and tokenize test queries for each dataset
for dataset_name in "nq" "trivia" "entity_questions"; do
  # Annotate entities in the test queries
  python scripts/annotate_entities.py \
    --dataset_dir ${WIKIPEDIA_QA_DATA_DIR}/queries_${dataset_name}_test \
    --output_dir ${WIKIPEDIA_QA_DATA_DIR}/annotated/queries_${dataset_name}_test \
    --entity_linker dictionary \
    --dictionary_path ${ENTITY_LINKER_DIR}

  # Tokenize annotated test queries
  python scripts/tokenize_dataset.py \
    --preprocessed_dataset_dir ${WIKIPEDIA_QA_DATA_DIR}/annotated/queries_${dataset_name}_test \
    --output_dir ${WIKIPEDIA_QA_DATA_DIR}/tokenized/queries_${dataset_name}_test \
    --model_name_or_path ${BASE_MODEL_NAME} \
    --entity_vocab_file ${WIKIPEDIA_DATA_DIR}/entity_vocab.tsv
done

# Annotate entities in passages
python scripts/annotate_entities.py \
  --dataset_dir ${WIKIPEDIA_QA_DATA_DIR}/passages \
  --output_dir ${WIKIPEDIA_QA_DATA_DIR}/annotated/passages \
  --entity_linker dictionary \
  --dictionary_path ${ENTITY_LINKER_DIR}

# Tokenize annotated passages
python scripts/tokenize_dataset.py \
  --preprocessed_dataset_dir ${WIKIPEDIA_QA_DATA_DIR}/annotated/passages \
  --output_dir ${WIKIPEDIA_QA_DATA_DIR}/tokenized/passages \
  --model_name_or_path ${BASE_MODEL_NAME} \
  --entity_vocab_file ${WIKIPEDIA_DATA_DIR}/entity_vocab.tsv
```

## Training

```bash
# Directory to store entity embeddings
ENTITY_EMBEDDING_DIR="data/entity_embeddings"

# Directory to store Wikipedia data
WIKIPEDIA_DATA_DIR="data/wikipedia"

# Directory to store training outputs
MODEL_OUTPUT_DIR="outputs"

# Hugging Face model name used to compute entity embeddings
BASE_MODEL_NAME="bert-base-uncased"

# Number of GPUs used to compute entity embeddings
NUM_GPUS=8

# Launch distributed training using Accelerate with DeepSpeed ZeRO stage 3.  
# This command trains with mixed precision (fp16) on multiple GPUs, using precomputed entity embeddings and vocabulary.  
# Training datasets include tokenized queries and passages built above.
# Checkpoints and logs are saved to the specified output directory.
accelerate launch \
  --num_processes ${NUM_GPUS} \
  --num_machines 1 \
  --use_deepspeed \
  --zero_stage 3 \
  --mixed_precision fp16 \
  src/kembed/train.py \
  --fp16 \
  --output_dir ${MODEL_OUTPUT_DIR} \
  --per_device_train_batch_size 16 \
  --learning_rate 2e-5 \
  --num_train_epochs 40 \
  --warmup_ratio 0.1 \
  --lr_scheduler_type linear \
  --dataloader_num_workers 8 \
  --model_name_or_path ${BASE_MODEL_NAME} \
  --entity_vocab_file ${WIKIPEDIA_DATA_DIR}/entity_vocab.tsv \
  --entity_embedding_dir ${ENTITY_EMBEDDING_DIR} \
  --training_dataset_dir "${WIKIPEDIA_QA_DATA_DIR}/train_*" \
  --query_dataset_dir "${WIKIPEDIA_QA_DATA_DIR}/tokenized/queries_*_train" \
  --passage_dataset_dir ${WIKIPEDIA_QA_DATA_DIR}/tokenized/passages
```

## Uploading Model and Tokenizer to Hugging Face Hub

```bash
# Hugging Face repository ID for pushing the model and tokenizer
HF_REPO_ID="user/model_name"

# Directory to store the tokenizer
TOKENIZER_DIR=${MODEL_OUTPUT_DIR}/tokenizer

# Push the model to the Hugging Face Hub.
# To keep the model private, add the --private flag.
python scripts/push_model_to_hub.py \
  --model_name_or_path ${MODEL_OUTPUT_DIR} \
  --hf_repo_id ${HF_REPO_ID}

# Build and push the tokenizer to the Hugging Face Hub.
# To keep the tokenizer private, add the --private flag.
python scripts/build_hf_tokenizer.py \
  --output_dir ${TOKENIZER_DIR} \
  --entity_linker_dir ${ENTITY_LINKER_DIR} \
  --entity_embedding_dir ${ENTITY_EMBEDDING_DIR} \
  --hf_repo_id ${HF_REPO_ID}
```

## Evaluation

```bash
# Directory to store embeddings
EMBEDDING_DIR=embeddings

# Encode all passages into embeddings using the trained model
accelerate launch \
  --num_processes ${NUM_GPUS} \
  --num_machines 1 \
  scripts/encode_dataset.py \
  --model_name_or_path ${MODEL_OUTPUT_DIR} \
  --dataset_dir ${WIKIPEDIA_QA_DATA_DIR}/tokenized/passages \
  --output_dir "${EMBEDDING_DIR}/passages" \
  --max_len 256

# For each dataset, encode queries and run evaluation
for dataset_name in "nq" "trivia" "entity_questions"; do
  # Encode queries for the test set
  accelerate launch \
    --num_processes ${NUM_GPUS} \
    --num_machines 1 \
    scripts/encode_dataset.py \
    --model_name_or_path ${MODEL_OUTPUT_DIR} \
    --dataset_dir ${WIKIPEDIA_QA_DATA_DIR}/tokenized/queries_${dataset_name}_test \
    --output_dir ${EMBEDDING_DIR}/queries_${dataset_name}_test \
    --max_len 32

  # Evaluate retrieval performance
  python scripts/evaluate.py \
    --query_embedding_file "${EMBEDDING_DIR}/queries_${dataset_name}_test/embeddings_*.pt" \
    --passage_embedding_file "${EMBEDDING_DIR}/passages/embeddings_*.pt" \
    --query_dataset_dir ${WIKIPEDIA_QA_DATA_DIR}/queries_${dataset_name}_test \
    --passage_dataset_dir ${WIKIPEDIA_QA_DATA_DIR}/passages \
    --mode "qa" \
    --k 100
done
```
