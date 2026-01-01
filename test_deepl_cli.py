from deepl import DeepLCLI
import asyncio

async def test():
    try:
        print("Testing positional arguments...")
        cli = DeepLCLI("en", "vi")
        print("Positional arguments OK")
    except Exception as e:
        print(f"Positional arguments failed: {e}")

    try:
        print("Testing fr_lang keyword argument...")
        cli = DeepLCLI(fr_lang="en", to_lang="vi")
        print("fr_lang keyword argument OK")
    except Exception as e:
        print(f"fr_lang keyword argument failed: {e}")

    try:
        print("Testing fr keyword argument...")
        cli = DeepLCLI(fr="en", to="vi")
        print("fr keyword argument OK")
    except Exception as e:
        print(f"fr keyword argument failed: {e}")

if __name__ == "__main__":
    asyncio.run(test())
