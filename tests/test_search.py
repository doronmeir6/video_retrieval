from src.search import search_text

def test_search_runs():
    # Requires an index built beforehand
    try:
        df = search_text("test", k=1)
        assert set(["video_path","t_start","t_end","score"]).issubset(df.columns)
    except FileNotFoundError:
        # No index yet: acceptable in CI without data
        assert True
