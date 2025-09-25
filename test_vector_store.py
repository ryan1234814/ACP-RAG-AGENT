import os
import sys
import json

# Ensure we can import from rag_age
ROOT = os.path.dirname(__file__)
sys.path.append(os.path.join(ROOT, 'rag_age'))

from vector_store import diagnose, get_vector_store, DB_PATH


def main():
    info = diagnose()
    print('Diagnostics:')
    print(json.dumps(info, indent=2))

    if not info.get('DATA_DIR_EXISTS'):
        print('\nERROR: DATA_DIR does not exist. Create the directory shown above and add at least one PDF.')
        return
    if info.get('PDF_COUNT', 0) == 0:
        print('\nERROR: No PDFs found. Add at least one .pdf to the directory shown above.')
        return
    if not info.get('GOOGLE_API_KEY_PRESENT'):
        print('\nERROR: GOOGLE_API_KEY is not set. Set it and rerun.')
        return

    print('\nAttempting to build/load the vector store...')
    db = get_vector_store()
    try:
        # FAISS index size (number of vectors)
        # Note: db.index is a faiss.Index object; ntotal is vector count
        size = getattr(db.index, 'ntotal', None)
        print(f'Vector store ready at: {os.path.abspath(DB_PATH)}; size: {size}')
    except Exception as e:
        print('Loaded vector store, but could not read size:', e)

    # Optional: quick similarity search if possible
    try:
        results = db.similarity_search('test query', k=1)
        if results:
            print('\nSimilarity search sample result (first 200 chars):')
            print(results[0].page_content[:200].replace('\n', ' '))
        else:
            print('\nSimilarity search returned no results.')
       
        for i, doc in enumerate(results, 1):
            print(f'\nResult {i}:')
            print('Source:', doc.metadata.get('source'))
            print('Page:', doc.metadata.get('page'))
            print('Snippet:', doc.page_content[:500].replace('\n', ' '))    
    except Exception as e:
        print('\nSimilarity search failed:', e)


if __name__ == '__main__':
    main()
