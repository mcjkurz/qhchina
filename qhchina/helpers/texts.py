import logging
import re
from collections import Counter
from collections.abc import Generator, Iterable
from pathlib import Path

logger = logging.getLogger("qhchina.helpers.texts")


__all__ = [
    'detect_encoding',
    'load_text',
    'load_texts',
    'load_stopwords',
    'get_stopword_languages',
    'split_into_chunks',
    'split_into_sentences',
    'download_corpus',
    'download_file',
    'list_remote_corpora',
    'LineSentenceFile',
    'iter_batches',
    'build_vocab_from_iter',
]


class LineSentenceFile:
    """
    Restartable iterable that streams sentences from a text file.
    
    Enables memory-efficient training on large corpora by reading sentences 
    directly from disk. File format is one sentence per line, with tokens 
    separated by spaces.
    
    Args:
        filepath: Path to the corpus file.
        limit: Maximum number of sentences to read. None reads the entire file.
    
    Example:
        reader = LineSentenceFile("corpus.txt")
        for sentence in reader:
            print(sentence)
        
        # Read only the first 1000 sentences
        reader = LineSentenceFile("corpus.txt", limit=1000)
    """
    
    def __init__(self, filepath: str, limit: int | None = None):
        self.filepath = filepath
        self.limit = limit
        self.sentence_count, self.token_count = self._count_file()
    
    def _count_file(self) -> tuple[int, int]:
        """Count sentences and tokens by iterating through the file once."""
        sentence_count = 0
        token_count = 0
        with open(self.filepath, 'r', encoding='utf-8') as f:
            for line in f:
                tokens = line.split()
                if tokens:
                    sentence_count += 1
                    token_count += len(tokens)
                    if self.limit is not None and sentence_count >= self.limit:
                        break
        return sentence_count, token_count
    
    def __iter__(self):
        """Yield sentences one at a time."""
        count = 0
        with open(self.filepath, 'r', encoding='utf-8') as f:
            for line in f:
                tokens = line.split()
                if tokens:
                    yield tokens
                    count += 1
                    if self.limit is not None and count >= self.limit:
                        return
    
    def __len__(self) -> int:
        """Return the number of sentences in the file."""
        return self.sentence_count
    
    def __repr__(self) -> str:
        limit_str = f", limit={self.limit}" if self.limit is not None else ""
        return (
            f"LineSentenceFile({self.filepath!r}, "
            f"sentences={self.sentence_count:,}, tokens={self.token_count:,}{limit_str})"
        )


def iter_batches(
    texts: Iterable[list[str]],
    batch_words: int = 100_000,
    max_length: int | None = 256,
) -> Generator[list[list[str]], None, None]:
    """
    Yield batches of tokenized texts grouped by total token count.
    
    Streams through the iterable without materializing the full corpus.
    Texts longer than *max_length* are truncated; empty texts are skipped.
    
    Args:
        texts: Iterable of tokenized texts (sentences or documents).
        batch_words: Target token count per batch.
        max_length: Truncate texts longer than this. None disables truncation.
    
    Yields:
        list[list[str]]: Batches where total tokens <= *batch_words*.

    Example:
        >>> from qhchina.helpers import iter_batches
        >>> poems = [
        ...     ["春", "风", "又", "绿"],
        ...     ["江", "南", "岸"],
        ...     ["明", "月", "何", "时", "照", "我", "还"],
        ... ]
        >>> for batch in iter_batches(poems, batch_words=7):
        ...     print(batch)
        [['春', '风', '又', '绿'], ['江', '南', '岸']]
        [['明', '月', '何', '时', '照', '我', '还']]
    """
    batch: list[list[str]] = []
    word_count = 0
    validated = False
    
    for text in texts:
        if not validated and text:
            if not isinstance(text, list):
                raise ValueError(
                    "input must be an iterable of lists (tokenized texts), "
                    f"but got an iterable of {type(text).__name__}"
                )
            validated = True
        if not text:
            continue
        if max_length is not None:
            text = text[:max_length]
        text_len = len(text)
        
        if word_count + text_len <= batch_words:
            batch.append(text)
            word_count += text_len
        else:
            if batch:
                yield batch
            batch = [text]
            word_count = text_len
    
    if batch:
        yield batch


def build_vocab_from_iter(
    texts: Iterable[list[str]],
    max_length: int | None = 256,
) -> tuple[Counter, Counter, int]:
    """
    Build vocabulary statistics by streaming through tokenized texts (pass 1 of 2).
    
    Collects word counts, document-frequency counts, and total text count
    in a single pass. Texts longer than *max_length* are truncated.
    
    Args:
        texts: Restartable iterable of tokenized texts (sentences or documents).
        max_length: Truncate texts longer than this. None disables truncation.
    
    Returns:
        tuple: (word_counts, doc_counts, n_texts)
            - word_counts (Counter): Total token counts across all texts.
            - doc_counts (Counter): Number of texts each word appears in.
            - n_texts (int): Total number of non-empty texts.
    
    Raises:
        ValueError: If the iterable is empty or yields only empty texts.

    Example:
        >>> from qhchina.helpers import build_vocab_from_iter
        >>> texts = [
        ...     ["山", "雨", "欲", "来"],
        ...     ["雨", "过", "天", "青"],
        ...     ["山", "高", "水", "长", "山"],
        ... ]
        >>> word_counts, doc_counts, n_texts = build_vocab_from_iter(texts)
        >>> word_counts["山"], doc_counts["山"], n_texts
        (3, 2, 3)
    """
    word_counts: Counter = Counter()
    doc_counts: Counter = Counter()
    n_texts = 0
    total_seen = 0
    validated = False
    
    for text in texts:
        total_seen += 1
        if not validated and text:
            if not isinstance(text, list):
                raise ValueError(
                    "input must be an iterable of lists (tokenized texts), "
                    f"but got an iterable of {type(text).__name__}"
                )
            validated = True
        if not text:
            continue
        if max_length is not None:
            text = text[:max_length]
        n_texts += 1
        word_counts.update(text)
        doc_counts.update(set(text))
    
    if total_seen == 0:
        raise ValueError("input cannot be empty")
    if n_texts == 0:
        raise ValueError("all input texts are empty")
    
    return word_counts, doc_counts, n_texts


def detect_encoding(filename, num_bytes=10000):
    """
    Detects the encoding of a file.
    
    Args:
        filename (str): The path to the file.
        num_bytes (int): Number of bytes to read for detection. Default is 10000.
            Larger values may be more accurate but slower.
    
    Returns:
        str: The detected encoding (e.g., 'utf-8', 'gb2312', 'gbk', 'big5').
    
    Raises:
        ImportError: If chardet is not installed.

    Example:
        >>> from qhchina.helpers import detect_encoding, load_text
        >>> detect_encoding("云栖镇志.txt")      # an old file saved on a GB-encoded system
        'gb18030'
        >>> text = load_text("云栖镇志.txt", encoding="auto")   # detect and decode in one step
    """
    try:
        import chardet
    except ImportError:
        raise ImportError(
            "The 'chardet' package is required for automatic encoding detection. "
            "Install it with: pip install chardet"
        )
    
    with open(filename, 'rb') as file:
        raw_data = file.read(num_bytes)
    
    result = chardet.detect(raw_data)
    encoding = result['encoding']
    
    # Handle common encoding aliases and edge cases
    if encoding is None:
        return 'utf-8'  # Fallback to UTF-8
    
    # Normalize some common Chinese encoding names
    encoding_lower = encoding.lower()
    if encoding_lower in ('gb2312', 'gbk', 'gb18030'):
        # Use gb18030 as it's a superset of GB2312 and GBK
        return 'gb18030'
    
    return encoding


def load_text(filename, encoding="utf-8"):
    """
    Loads text from a file.

    Args:
        filename (str): The filename to load text from.
        encoding (str): The encoding of the file. Default is "utf-8".
            Use "auto" to automatically detect the encoding.
    
    Returns:
        str: The text content of the file.

    Example:
        >>> from qhchina.helpers import load_text
        >>> text = load_text("云栖镇志.txt")                    # UTF-8 (default)
        >>> text[:15]
        '云栖镇在县北六十里，四面皆山。'
        >>> old = load_text("云栖镇志_旧抄本.txt", encoding="auto")  # unknown encoding
    """
    if not isinstance(filename, str):
        raise ValueError("filename must be a string")
    
    if encoding == "auto":
        encoding = detect_encoding(filename)
    
    with open(filename, 'r', encoding=encoding) as file:
        return file.read()

def load_texts(filenames, encoding="utf-8"):
    """
    Loads text from multiple files.

    Args:
        filenames (list): A list of filenames to load text from.
        encoding (str): The encoding of the files. Default is "utf-8".
            Use "auto" to automatically detect encoding for each file.
    
    Returns:
        list: A list of text contents from the files.

    Example:
        >>> from qhchina.helpers import load_texts
        >>> files = ["县志/卷一.txt", "县志/卷二.txt", "县志/卷三.txt"]
        >>> volumes = load_texts(files)
        >>> len(volumes)
        3
        >>> # Files collected from different sources may use different encodings:
        >>> volumes = load_texts(files, encoding="auto")
    """
    if isinstance(filenames, str):
        filenames = [filenames]
    
    texts = []
    for filename in filenames:
        texts.append(load_text(filename, encoding))
    return texts

def load_stopwords(language: str = "zh_sim") -> set:
    """
    Load stopwords from a file for the specified language.
    
    Supports prefix matching: if the language code doesn't match an exact file,
    all files starting with that prefix will be loaded and combined.

    Available bundled stopword lists:
    - ``zh_sim``: Modern Chinese (Simplified).
    - ``zh_tr``: Modern Chinese (Traditional).
    - ``zh_cl_sim``: Classical Chinese (Simplified script).
    - ``zh_cl_tr``: Classical Chinese (Traditional script).

    Useful prefixes:
    - ``zh``: Combines all Chinese lists above.
    - ``zh_cl``: Combines both classical lists.
    
    Args:
        language: Language code or prefix (default: "zh_sim" for simplified Chinese).
                  - Exact match: "zh_sim" loads zh_sim.txt only
                  - Prefix match: "zh" loads all files starting with "zh" (zh_sim, zh_tr, zh_cl_sim, zh_cl_tr)
                  - Prefix match: "zh_cl" loads zh_cl_sim.txt and zh_cl_tr.txt
                  Use get_stopword_languages() to see available options.
    
    Returns:
        Set of stopwords (combined from all matching files)
    
    Raises:
        ValueError: If no matching stopwords files are found.

    Example:
        >>> from qhchina.helpers import load_stopwords
        >>> stopwords = load_stopwords("zh_sim")
        >>> tokens = ["我们", "在", "山顶", "看", "了", "一", "场", "日出"]
        >>> [t for t in tokens if t not in stopwords]
        ['山顶', '场', '日出']

        Classical Chinese has its own lists:

        >>> classical = load_stopwords("zh_cl_sim")
        >>> [c for c in "学而时习之不亦说乎" if c not in classical]
        ['学', '时', '习', '说']
    """
    import os
    
    # Get the current file's directory (helpers)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Go up one level to the qhchina package root and construct the path to stopwords
    package_root = os.path.abspath(os.path.join(current_dir, '..'))
    stopwords_dir = os.path.join(package_root, 'data', 'stopwords')
    
    # Get all available stopword files
    try:
        all_files = [f for f in os.listdir(stopwords_dir) if f.endswith('.txt')]
    except FileNotFoundError:
        raise ValueError(f"Stopwords directory not found: {stopwords_dir}")
    
    # Check for exact match first
    exact_match = f'{language}.txt'
    if exact_match in all_files:
        matching_files = [exact_match]
    else:
        # Prefix matching: find all files starting with the language prefix
        # Use underscore or end-of-name to ensure proper prefix matching
        # e.g., "zh" matches "zh_sim.txt" but "zh_c" matches "zh_cl_sim.txt"
        matching_files = [
            f for f in all_files 
            if f.startswith(language) and (
                f == f'{language}.txt' or 
                f[len(language)] == '_'
            )
        ]
    
    if not matching_files:
        available = sorted([f[:-4] for f in all_files])
        raise ValueError(
            f"No stopwords files found matching '{language}'. "
            f"Available options: {available}. "
            f"Note: Use exact names like 'zh_sim' or prefixes like 'zh' to load multiple files."
        )
    
    # Load and combine stopwords from all matching files
    stopwords = set()
    for filename in matching_files:
        filepath = os.path.join(stopwords_dir, filename)
        with open(filepath, 'r', encoding='utf-8') as f:
            stopwords.update(line.strip() for line in f if line.strip())
    
    return stopwords

def get_stopword_languages() -> list:
    """
    Get all available stopword language codes.
    
    Returns:
        List of available language codes (e.g., ['zh_sim', 'zh_cl_sim', 'zh_cl_tr'])

    Example:
        >>> from qhchina.helpers import get_stopword_languages
        >>> get_stopword_languages()
        ['zh_cl_sim', 'zh_cl_tr', 'zh_sim', 'zh_tr']
    """
    import os
    
    # Get the current file's directory (helpers)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Go up one level to the qhchina package root and construct the path to stopwords
    package_root = os.path.abspath(os.path.join(current_dir, '..'))
    stopwords_dir = os.path.join(package_root, 'data', 'stopwords')
    
    # List all .txt files in the stopwords directory
    try:
        files = os.listdir(stopwords_dir)
        # Filter for .txt files and remove the extension
        stopword_lists = [f[:-4] for f in files if f.endswith('.txt')]
        return sorted(stopword_lists)
    except FileNotFoundError:
        logger.warning(f"Stopwords directory not found at path {stopwords_dir}")
        return []
    
def split_into_chunks(sequence, chunk_size, overlap=0.0):
    """
    Splits text or a list of tokens into chunks with optional overlap between consecutive chunks.
    
    Args:
        sequence (str or list): The text string or list of tokens to be split.
        chunk_size (int): The size of each chunk (characters for text, items for lists).
        overlap (float): The fraction of overlap between consecutive chunks (0.0 to 1.0).
            Default is 0.0 (no overlap).
    
    Returns:
        list: A list of chunks. If input is a string, each chunk is a string.
            If input is a list, each chunk is a list of tokens.
            Note: The last chunk may be smaller than chunk_size if the sequence
            doesn't divide evenly.
    
    Raises:
        ValueError: If overlap is not between 0 and 1, or if chunk_size is not positive.

    Example:
        >>> from qhchina.helpers import split_into_chunks
        >>> text = "云栖镇的雨从清晨下到黄昏，茶馆里坐满了等雨停的人。"
        >>> split_into_chunks(text, 10)
        ['云栖镇的雨从清晨下到', '黄昏，茶馆里坐满了等', '雨停的人。']

        With 50% overlap, each chunk starts halfway through the previous one:

        >>> split_into_chunks(text, 10, overlap=0.5)
        ['云栖镇的雨从清晨下到', '从清晨下到黄昏，茶馆', '黄昏，茶馆里坐满了等', '里坐满了等雨停的人。']

        Token lists are split into lists of tokens:

        >>> tokens = ["茶馆", "里", "坐满", "了", "等", "雨", "停", "的", "人"]
        >>> split_into_chunks(tokens, 4)
        [['茶馆', '里', '坐满', '了'], ['等', '雨', '停', '的'], ['人']]
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if not 0 <= overlap < 1:
        raise ValueError("Overlap must be between 0 and 1")
        
    if not sequence:
        return []
    
    # Handle case where sequence is shorter than or equal to chunk_size
    if len(sequence) <= chunk_size:
        return [sequence]
    
    overlap_size = int(chunk_size * overlap)
    stride = max(1, chunk_size - overlap_size)  # Ensure stride is at least 1
    
    chunks = []
    i = 0
    while i < len(sequence):
        end = i + chunk_size
        if end >= len(sequence):
            # Last chunk - include all remaining elements
            chunks.append(sequence[i:])
            break
        else:
            chunks.append(sequence[i:end])
            i += stride

    return chunks

def split_into_sentences(text: str,
                         sentence_end_pattern: str = r"([。！？\.!?……]+)",
                         closing_marks: str = "」』”’）)》〉】〕",
                         strip: bool = True) -> list[str]:
    """
    Split text into sentences at sentence-ending punctuation.

    Each sentence keeps its ending punctuation. Closing quotation marks and
    brackets that directly follow the punctuation stay with the sentence they
    close, so ``他说：「好。」然后走了。`` splits into ``他说：「好。」`` and
    ``然后走了。``. Text after the last punctuation mark becomes a final sentence.

    Args:
        text (str): The text to split.
        sentence_end_pattern (str): Regular expression matching sentence endings.
            Wrap it in a capturing group to keep the punctuation in the sentences.
            Default matches runs of Chinese and Western full stops, exclamation
            and question marks, and ellipses. To split at clause level, add more
            marks, e.g. ``r"([。！？；;]+)"``.
        closing_marks (str): Characters moved from the start of a sentence to
            the end of the previous one. Use ``""`` to disable.
        strip (bool): If True (default), strip surrounding whitespace from each
            sentence and drop empty sentences.

    Returns:
        list[str]: The sentences, in order. Empty if the text is empty.

    Example:
        >>> from qhchina.helpers import split_into_sentences
        >>> split_into_sentences("他说：「好。」然后走了。天黑了")
        ['他说：「好。」', '然后走了。', '天黑了']
    """
    if not text:
        return []

    # Split by sentence-ending punctuation, but keep the punctuation
    raw_splits = re.split(sentence_end_pattern, text)

    # Combine sentence content with its ending punctuation
    sentences = []
    i = 0
    while i < len(raw_splits):
        if i + 1 < len(raw_splits) and re.match(sentence_end_pattern, raw_splits[i+1]):
            sentences.append(raw_splits[i] + raw_splits[i+1])
            i += 2
        else:
            if raw_splits[i].strip():
                sentences.append(raw_splits[i])
            i += 1

    # If no sentences were found, treat the whole text as one sentence
    if not sentences and text.strip():
        sentences = [text]

    # Attach closing marks at the start of a sentence to the previous sentence
    if closing_marks:
        attached = []
        for sentence in sentences:
            rest = sentence.lstrip(closing_marks)
            if attached and len(rest) < len(sentence):
                attached[-1] += sentence[:len(sentence) - len(rest)]
                sentence = rest
            if sentence.strip() or not attached:
                attached.append(sentence)
        sentences = attached

    if strip:
        sentences = [s.strip() for s in sentences if s.strip()]

    return sentences

def download_corpus(name: str, parent_dir: str | None = None, show_progress: bool = True) -> None:
    """
    Download a corpus folder from the qhchina-data GitHub repository.
    
    Downloads all .txt files from the specified corpus folder and saves them
    to a local directory.
    
    Args:
        name: Corpus name (e.g., "张爱玲", "songshi"). This corresponds to a 
            folder name under ``corpora/`` in the qhchina-data repository.
        parent_dir: Parent directory where the corpus folder will be created.
            If None (default), uses the current working directory.
        show_progress: If True (default), display a progress bar showing
            cumulative kilobytes downloaded.
        
    Raises:
        ImportError: If requests is not installed.
        ValueError: If the corpus is not found or contains no .txt files.
        requests.RequestException: If the download fails.
        
    Example:
        Basic usage::
        
            from qhchina import download_corpus
            
            # Download to current directory
            download_corpus("张爱玲")
            # Creates ./张爱玲/张爱玲_倾城之恋.txt, ./张爱玲/张爱玲_金锁记.txt, ...
            
            # Download to a specific parent directory
            download_corpus("张爱玲", parent_dir="corpora")
            # Creates ./corpora/张爱玲/...
        
        Full workflow with segmentation and analysis::
        
            import os
            from qhchina import download_corpus, load_stopwords
            from qhchina.preprocessing import create_segmenter
            from qhchina.analytics import compare_corpora
            
            # Download two corpora
            download_corpus("莫言", parent_dir="corpora")
            download_corpus("张爱玲", parent_dir="corpora")
            
            # Set up segmenter with stopwords
            stopwords = load_stopwords("zh")
            segmenter = create_segmenter(
                backend="jieba", 
                strategy="sentence",
                filters={"stopwords": stopwords}
            )
            
            # Load and segment texts
            moyan_sentences = []
            for filename in os.listdir("corpora/莫言"):
                if filename.endswith(".txt"):
                    with open(f"corpora/莫言/{filename}", encoding="utf-8") as f:
                        moyan_sentences.extend(segmenter.segment(f.read()))
            
            zal_sentences = []
            for filename in os.listdir("corpora/张爱玲"):
                if filename.endswith(".txt"):
                    with open(f"corpora/张爱玲/{filename}", encoding="utf-8") as f:
                        zal_sentences.extend(segmenter.segment(f.read()))
            
            # Compare the two corpora using Fisher's exact test
            results = compare_corpora(
                moyan_sentences, zal_sentences,
                filters={"min_count": 5, "max_p": 0.05}
            )
    """
    import time
    from tqdm.auto import tqdm
    from .github import query_github_api, download_file as _download_file
    
    # Determine output directory
    if parent_dir is None:
        output_dir = Path.cwd() / name
    else:
        output_dir = Path(parent_dir) / name
    
    # Query GitHub API for corpus contents
    api_path = f"corpora/{name}"
    try:
        contents = query_github_api(api_path)
    except ValueError as e:
        available = list_remote_corpora()
        raise ValueError(
            f"Corpus '{name}' not found. Available corpora: {available}"
        ) from e
    
    # Filter for .txt files
    txt_files = [
        item for item in contents 
        if item['type'] == 'file' and item['name'].endswith('.txt')
    ]
    
    if not txt_files:
        raise ValueError(
            f"No .txt files found in corpus '{name}'. "
            f"Check available corpora with list_remote_corpora()."
        )
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    pbar = None
    start_time = None
    if show_progress:
        start_time = time.time()
        pbar = tqdm(
            total=len(txt_files),
            desc=f"Downloading {name}",
            unit="file",
            bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}{postfix}]",
        )
        pbar.set_postfix_str("0.0 KB/s")

    # Download each file
    total_size = 0
    for file_info in txt_files:
        dest_path = output_dir / file_info["name"]
        _download_file(
            file_info["download_url"],
            dest_path,
            expected_size=file_info.get("size"),
        )

        file_size = dest_path.stat().st_size
        total_size += file_size

        if pbar is not None:
            elapsed = time.time() - start_time
            if elapsed > 0:
                bps = total_size / elapsed  # bytes/s
                if bps >= 1024 * 1024:
                    speed_str = f"{bps / (1024 * 1024):.1f} MB/s"
                else:
                    speed_str = f"{bps / 1024:.1f} KB/s"

                pbar.set_postfix_str(speed_str, refresh=False)

            pbar.update(1)

    if pbar is not None:
        pbar.close()


def download_file(path: str, output_dir: str | None = None) -> None:
    """
    Download a single file from the qhchina-data GitHub repository.
    
    Args:
        path: Path to the file in the repository (e.g., "corpora/莫言/莫言_丰乳肥臀.txt",
            "fonts/NotoSerifSC-Regular.otf"). The path is relative to the repository root.
        output_dir: Directory where the file will be saved. If None (default),
            uses the current working directory.
        
    Raises:
        ImportError: If requests is not installed.
        ValueError: If the file is not found.
        requests.RequestException: If the download fails.
        
    Example:
        >>> from qhchina import download_file
        >>> 
        >>> # Download to current directory
        >>> download_file("corpora/莫言/莫言_丰乳肥臀.txt")
        >>> # Creates ./莫言_丰乳肥臀.txt
        >>> 
        >>> # Download to a specific directory
        >>> download_file("corpora/莫言/莫言_丰乳肥臀.txt", output_dir="texts")
        >>> # Creates ./texts/莫言_丰乳肥臀.txt
    """
    from .github import download_file as _download_file, query_github_api
    
    # Normalize path (remove leading slash if present)
    path = path.lstrip('/')
    
    # Get file info from GitHub API
    # We need to query the parent directory to get the download URL
    path_parts = path.rsplit('/', 1)
    if len(path_parts) == 2:
        parent_path, filename = path_parts
    else:
        parent_path, filename = '', path_parts[0]
    
    try:
        contents = query_github_api(parent_path) if parent_path else query_github_api('')
    except ValueError as e:
        raise ValueError(f"Repository path not found: '{parent_path}'") from e
    
    # Find the file
    file_info = None
    for item in contents:
        if item['type'] == 'file' and item['name'] == filename:
            file_info = item
            break
    
    if file_info is None:
        raise ValueError(f"File '{filename}' not found in '{parent_path}'")
    
    # Determine output path
    if output_dir is None:
        dest_path = Path.cwd() / filename
    else:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        dest_path = output_path / filename
    
    # Download the file
    _download_file(
        file_info['download_url'],
        dest_path,
        expected_size=file_info.get('size'),
    )


def list_remote_corpora() -> list[str]:
    """
    List available corpora in the qhchina-data GitHub repository.
    
    Returns:
        List of corpus names (folder names under ``corpora/``).
        
    Raises:
        ImportError: If requests is not installed.
        requests.RequestException: If the API request fails.
        
    Example:
        >>> from qhchina import list_remote_corpora
        >>> corpora = list_remote_corpora()
        >>> print(corpora)
        ['张爱玲', '沈从文', '莫言', ...]
    """
    from .github import query_github_api
    
    contents = query_github_api('corpora')
    
    corpora = [
        item['name'] 
        for item in contents 
        if item['type'] == 'dir'
    ]
    
    return sorted(corpora)
