
try:
    # Simulate import
    from math import sqrt as process_vision_info
    HAS_UTILS = True
except:
    HAS_UTILS = False

def process_vision_info(messages):
    print("Local function called")
    return [], []

def main():
    if HAS_UTILS:
        print(f"Calling process_vision_info. Is it local? {process_vision_info.__name__}")
        process_vision_info([])

if __name__ == "__main__":
    main()
