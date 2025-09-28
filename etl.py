# processador_planos_tse.py (VERSÃO FINAL CORRIGIDA)

# --- Bibliotecas Padrão do Python ---
import time
import re
import os
import json
import io
import zipfile
from typing import List, Dict, Callable
from concurrent.futures import ThreadPoolExecutor, as_completed

# --- Bibliotecas de Terceiros ---
import requests
import pandas as pd
from PyPDF2 import PdfReader
import psycopg2
from psycopg2 import sql
from psycopg2.extras import execute_values
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from tqdm import tqdm
import torch
from langchain.text_splitter import RecursiveCharacterTextSplitter

# ==============================================================================
# PASSO 1: CONFIGURAÇÕES GERAIS E DE EXPERIMENTOS
# ==============================================================================

URL_BASE_PROPOSTAS = "https://cdn.tse.jus.br/estatistica/sead/odsele/proposta_governo/proposta_governo_2024_{UF}.zip"
URL_DADOS_CANDIDATOS = "https://cdn.tse.jus.br/estatistica/sead/odsele/consulta_cand/consulta_cand_2024.zip"

UFs = [
    #'AC', 
    'AL', 'AP', 'AM', 'BA', 'CE', 'DF', 'ES', 'GO', 'MA', 'MT', 'MS', 'MG',
    'PA', 'PB', 'PR', 'PE', 'PI', 'RJ', 'RN', 'RS', 'RO', 'RR', 'SC', 'SP', 'SE', 'TO'
]

MAX_WORKERS = 10
DB_BATCH_SIZE = 500
EMBEDDING_BATCH_SIZE = 16

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Usando dispositivo para embeddings: {DEVICE.upper()}")

BASE_TABLE_NAME = "propostas_governo_2024"

# Combinando os modelos que você queria com os novos sugeridos
MODELS_TO_EVALUATE = [
    {
        "name": "BAAI/bge-m3",
        "dimension": 1024,
        "short_name": "bgem3"
    },
    {
        "name": "sentence-transformers/LaBSE",
        "dimension": 768,
        "short_name": "labse"
    }
]

load_dotenv()
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "5432")
DB_NAME_POSTGRES = os.getenv("DB_NAME_POSTGRES", "postgres")
DB_USER = os.getenv("DB_USER", "postgres")
DB_PASS = os.getenv("DB_PASS", "postgres")

# ==============================================================================
# PASSO 2: FUNÇÕES DE LIMPEZA E ESTRATÉGIAS DE CHUNKING
# ==============================================================================

def clean_proposal_text(text: str) -> str:
    if not text: return ""
    text = text.lower()
    text = text.replace('\n', ' ').replace('\x00', '')
    text = re.sub(r'[_]{5,}', '', text)
    text = re.sub(r'\.{5,}', '', text)
    text = re.sub(r'[^\w\s\.,;:!?()@#$%&*"\'\-\[\]]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def chunk_fixed_size(raw_text: str, document_id: str, **kwargs) -> List[Dict]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=150, length_function=len, is_separator_regex=False
    )
    chunks_text = splitter.split_text(raw_text)
    final_chunks = []
    for i, chunk in enumerate(chunks_text):
        if chunk.strip():
            final_chunks.append({"document_id": document_id, "tipo": "Fixo", "chunk_part": f"parte_{i+1}", "chunk_text": chunk.strip()})
    return final_chunks

def chunk_recursive_langchain(raw_text: str, document_id: str, **kwargs) -> List[Dict]:
    splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ". ", ", ", " "], chunk_size=800, chunk_overlap=100, length_function=len
    )
    chunks_text = splitter.split_text(raw_text)
    final_chunks = []
    for i, chunk in enumerate(chunks_text):
        if chunk.strip():
            final_chunks.append({"document_id": document_id, "tipo": "Recursivo", "chunk_part": f"parte_{i+1}", "chunk_text": chunk.strip()})
    return final_chunks

CHUNKING_STRATEGIES = {"fixed": chunk_fixed_size, "recursive_langchain": chunk_recursive_langchain}

# ==============================================================================
# PASSO 3: FUNÇÕES DE ACESSO À REDE, DADOS E BANCO
# ==============================================================================

def connect_to_postgres(host, port, db, user, pwd):
    try:
        conn = psycopg2.connect(host=host, port=port, database=db, user=user, password=pwd)
        print("Conexão com PostgreSQL bem-sucedida.")
        return conn
    except psycopg2.OperationalError as e:
        print(f"Erro ao conectar ao PostgreSQL: {e}")
        raise

def create_pg_table(conn, table_name: str, model_dimension: int):
    """Cria uma tabela no PostgreSQL com suporte a vetores, se ela não existir."""
    with conn.cursor() as cursor:
        cursor.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        
        # A LINHA ABAIXO FOI COMENTADA PARA NÃO APAGAR OS DADOS EXISTENTES
        # cursor.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(sql.Identifier(table_name)))
        
        # A linha de criação da tabela precisa ser mudada para "CREATE TABLE IF NOT EXISTS"
        create_table_sql = sql.SQL("""
        CREATE TABLE IF NOT EXISTS {} (
            id SERIAL PRIMARY KEY, document TEXT, metadata JSONB, embedding VECTOR({})
        );""").format(sql.Identifier(table_name), sql.Literal(model_dimension))
        cursor.execute(create_table_sql)
        conn.commit()
        # A mensagem de sucesso pode ser enganosa agora, vamos ajustá-la
        print(f"Tabela '{table_name}' garantida (criada se não existia).")

def batch_insert_data(conn, table_name: str, data_to_insert: List[tuple]):
    if not data_to_insert: return
    insert_sql = sql.SQL("INSERT INTO {} (document, metadata, embedding) VALUES %s").format(sql.Identifier(table_name))
    with conn.cursor() as cursor:
        execute_values(cursor, insert_sql, data_to_insert)

def download_and_prepare_candidate_data() -> pd.DataFrame:
    print(f"Baixando dados consolidados dos candidatos de: {URL_DADOS_CANDIDATOS}")
    response = requests.get(URL_DADOS_CANDIDATOS)
    response.raise_for_status()
    all_dfs = []
    with zipfile.ZipFile(io.BytesIO(response.content)) as z:
        csv_files = [f for f in z.namelist() if f.endswith('.csv')]
        for filename in tqdm(csv_files, desc="Processando CSVs de candidatos"):
            with z.open(filename) as f:
                try:
                    df = pd.read_csv(f, encoding='ISO-8859-1', sep=';', low_memory=False)
                    all_dfs.append(df)
                except Exception as e:
                    print(f"Não foi possível ler o arquivo {filename}: {e}")
    print("Concatenando e filtrando dados dos candidatos...")
    consolidated_df = pd.concat(all_dfs, ignore_index=True)
    cargos_de_interesse = ['PREFEITO', 'VICE-PREFEITO']
    candidatos_df = consolidated_df[consolidated_df['DS_CARGO'].isin(cargos_de_interesse)].copy()
    candidatos_df.drop_duplicates(subset=['SQ_CANDIDATO'], keep='first', inplace=True)
    print(f"Dados de {len(candidatos_df)} candidatos a prefeito/vice carregados.")
    return candidatos_df

def process_state_zip(uf: str, session: requests.Session, candidate_df: pd.DataFrame, chunking_function: Callable) -> List[Dict]:
    """Baixa o zip de propostas de um estado, processa os PDFs e gera os chunks."""
    all_chunks_from_state = []
    url = URL_BASE_PROPOSTAS.format(UF=uf)
    try:
        response = session.get(url, timeout=120)
        response.raise_for_status()

        with zipfile.ZipFile(io.BytesIO(response.content)) as z:
            pdf_files = [f for f in z.namelist() if f.endswith('.pdf')]
            propostas = {} 

            for pdf_file in pdf_files:
                match = re.search(r"\d{4}[A-Z]{2}(\d+)_(\d{2})\.pdf", pdf_file)
                if not match: continue

                cod_cand = int(match.group(1))
                if cod_cand not in propostas:
                    propostas[cod_cand] = []

                try:
                    with z.open(pdf_file) as f:
                        pdf_stream = io.BytesIO(f.read())
                        pdf_reader = PdfReader(pdf_stream)
                        text = "".join(page.extract_text() for page in pdf_reader.pages if page.extract_text())
                        propostas[cod_cand].append(text)
                except Exception as e:
                    print(f"  [AVISO] Ignorando PDF corrompido ou ilegível no estado {uf}: {pdf_file}. Erro: {e}")
                    continue

            for cod_cand, pages in propostas.items():
                full_text = clean_proposal_text(" ".join(pages))
                if not full_text: continue

                cand_row = candidate_df[candidate_df['SQ_CANDIDATO'] == cod_cand]
                
                if not cand_row.empty:
                    cand_data = cand_row.iloc[0]
                    metadata = {
                        "sq_candidato": str(cand_data.get('SQ_CANDIDATO')),
                        "nome_candidato": str(cand_data.get('NM_CANDIDATO', '')),
                        "nome_urna": str(cand_data.get('NM_URNA_CANDIDATO', '')),
                        "uf": str(cand_data.get('SG_UF', '')),
                        "cidade_ue": str(cand_data.get('NM_UE', '')),
                        "partido": str(cand_data.get('SG_PARTIDO', '')),
                        "numero_partido": str(cand_data.get('NR_PARTIDO', '')),
                        "cargo": str(cand_data.get('DS_CARGO', ''))
                    }
                else:
                    metadata = {
                        "sq_candidato": str(cod_cand),
                        "nome_candidato": "Não Encontrado",
                        "nome_urna": "Não Encontrado",
                        "uf": uf,
                        "cidade_ue": "Não Encontrado",
                        "partido": "N/D",
                        "numero_partido": "N/D",
                        "cargo": "Não Encontrado"
                    }

                document_id = f"{metadata.get('uf', uf)}_{metadata.get('sq_candidato', str(cod_cand))}"
                
                chunks = chunking_function(raw_text=full_text, document_id=document_id)
                for chunk in chunks:
                    chunk['metadata'] = metadata
                all_chunks_from_state.extend(chunks)

    except requests.exceptions.RequestException as e:
        if e.response and e.response.status_code == 404:
            pass 
        else:
            print(f"Erro de rede ao processar estado {uf}: {e}")

    return all_chunks_from_state

# ==============================================================================
# PASSO 4: FUNÇÃO PRINCIPAL DE ORQUESTRAÇÃO
# ==============================================================================

def run_processor(model: SentenceTransformer, conn, table_name: str, chunking_function: Callable, candidate_df: pd.DataFrame):
    session = requests.Session()
    all_chunks = []
    print(f"\n--- Iniciando processamento concorrente para {len(UFs)} estados ---")
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_uf = {executor.submit(process_state_zip, uf, session, candidate_df, chunking_function): uf for uf in UFs}
        progress = tqdm(as_completed(future_to_uf), total=len(UFs), desc="Processando Estados")
        for future in progress:
            uf = future_to_uf[future]
            try:
                chunks_from_state = future.result()
                if chunks_from_state:
                    all_chunks.extend(chunks_from_state)
                    progress.set_postfix_str(f"{uf} OK ({len(chunks_from_state)} chunks)")
                else:
                    progress.set_postfix_str(f"{uf} sem dados")
            except Exception as e:
                 print(f"Erro no futuro do estado {uf}: {e}")

    if not all_chunks:
        print("\nNenhum chunk foi gerado. Encerrando esta etapa.")
        return

    print(f"\nTotal de {len(all_chunks)} chunks gerados de todos os estados.")
    print(f"Gerando embeddings para {len(all_chunks)} chunks...")
    texts_to_embed = [chunk['chunk_text'] for chunk in all_chunks]
    embeddings = model.encode(
        texts_to_embed, show_progress_bar=True, batch_size=EMBEDDING_BATCH_SIZE, device=DEVICE
    )
    data_for_db = []
    for i, chunk in enumerate(all_chunks):
        metadata_json = json.dumps(chunk['metadata'], ensure_ascii=False, default=str)
        data_for_db.append((chunk['chunk_text'], metadata_json, embeddings[i].tolist()))

    print(f"Inserindo {len(data_for_db)} registros no banco de dados em lotes de {DB_BATCH_SIZE}...")
    try:
        for i in tqdm(range(0, len(data_for_db), DB_BATCH_SIZE), desc="Inserindo no BD"):
            batch = data_for_db[i:i + DB_BATCH_SIZE]
            batch_insert_data(conn, table_name, batch)
        conn.commit()
        print(f"Commit realizado. {len(data_for_db)} registros salvos na tabela '{table_name}'.")
    except Exception as e:
        print(f"Erro na inserção em lote: {e}")
        conn.rollback()

# ==============================================================================
# PASSO 5: ORQUESTRADOR DE EXPERIMENTOS
# ==============================================================================

def main():
    conn = None
    start_time = time.time()
    try:
        conn = connect_to_postgres(DB_HOST, DB_PORT, DB_NAME_POSTGRES, DB_USER, DB_PASS)
        candidate_df = download_and_prepare_candidate_data()
        for model_config in MODELS_TO_EVALUATE:
            model_name = model_config['name']
            model_short_name = model_config['short_name']
            model_dimension = model_config['dimension']
            print(f"\n{'='*25} INICIANDO EXPERIMENTOS COM O MODELO: {model_name.upper()} {'='*25}")
            print(f"Carregando modelo '{model_name}'...")
            model = SentenceTransformer(model_name, device=DEVICE)
            print("Modelo carregado com sucesso.")
            for strategy_name, chunking_function in CHUNKING_STRATEGIES.items():
                table_name = f"{BASE_TABLE_NAME}_{model_short_name}_{strategy_name}"
                print(f"\n--- Executando: Modelo='{model_short_name}', Estratégia='{strategy_name}', Tabela='{table_name}' ---")
                create_pg_table(conn, table_name, model_dimension)
                run_processor(model, conn, table_name, chunking_function, candidate_df)
                print(f"--- Experimento CONCLUÍDO: Modelo='{model_short_name}', Estratégia='{strategy_name}' ---")
        total_time = time.time() - start_time
        print(f"\n{'='*25} TODOS OS EXPERIMENTOS FORAM CONCLUÍDOS {'='*25}")
        print(f"Tempo total de execução: {total_time:.2f} segundos.")
    except Exception as e:
        print(f"\nOcorreu um erro crítico no processo: {e}")
        if conn: conn.rollback()
    finally:
        if conn:
            conn.close()
            print("\nConexão com PostgreSQL fechada.")

if __name__ == "__main__":
    main()