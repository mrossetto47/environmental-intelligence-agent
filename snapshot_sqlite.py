"""Transfere um SQLite de checkpoints FECHADO entre discos (ex.: Colab/Drive)."""

import argparse
import hashlib
from pathlib import Path
import shutil
import sqlite3
import tempfile


def sha256(caminho):
    with Path(caminho).open("rb") as arquivo:
        return hashlib.file_digest(arquivo, "sha256").hexdigest()


def copiar_banco_fechado(origem, destino):
    """Copia para caminho novo e verifica integridade; não abre SQLite no Drive.

    Pré-condição: TODAS as conexões da origem e do destino estão fechadas.
    Não é um backup online; não copiar só o arquivo principal se houver WAL.
    """
    origem = Path(origem).expanduser().resolve()
    destino = Path(destino).expanduser().resolve()
    if not origem.is_file():
        raise FileNotFoundError(origem)
    if destino.exists():
        raise FileExistsError(destino)
    for banco in (origem, destino):
        for sufixo in ("-wal", "-shm", "-journal"):
            if Path(str(banco) + sufixo).exists():
                raise RuntimeError(f"Arquivo auxiliar encontrado: {banco}{sufixo}. "
                                   "Feche o banco antes de copiar.")
    destino.parent.mkdir(parents=True, exist_ok=True)

    # Verifica o arquivo em disco local, não por SQL no filesystem montado.
    with tempfile.TemporaryDirectory() as pasta:
        copia = Path(pasta) / "snapshot.sqlite"
        shutil.copyfile(origem, copia)
        digest = sha256(copia)
        if digest != sha256(origem):
            raise RuntimeError("A origem mudou durante a cópia.")
        conn = sqlite3.connect(copia.as_uri() + "?mode=ro&immutable=1", uri=True)
        try:
            if conn.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
                raise RuntimeError("Falha de integridade SQLite.")
            if not conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='checkpoints'"
            ).fetchone():
                raise RuntimeError("Arquivo sem tabela de checkpoints.")
        finally:
            conn.close()
        # Só disponibiliza o snapshot após copiar e verificar os bytes.
        with tempfile.NamedTemporaryFile(
            dir=destino.parent, prefix=destino.name + "-", suffix=".tmp", delete=False
        ) as arquivo:
            temporario = Path(arquivo.name)
        try:
            shutil.copyfile(copia, temporario)
            if sha256(temporario) != digest:
                raise RuntimeError("Falha de verificação da cópia.")
            if destino.exists():
                raise FileExistsError(destino)
            temporario.rename(destino)
            if sha256(destino) != digest:
                raise RuntimeError("Falha de verificação do destino.")
        finally:
            temporario.unlink(missing_ok=True)
    return digest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("origem", type=Path)
    parser.add_argument("destino", type=Path)
    args = parser.parse_args()
    print("SHA-256:", copiar_banco_fechado(args.origem, args.destino))
