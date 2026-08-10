from agents.chat import answer

if __name__ == "__main__":
    print("Testing the chat agent...")
    
    # שליחת שאלה לבדיקת התקשורת עם ה-LLM
    response = answer("היי, תגיד שלום ותציג את עצמך בקצרה.", thread_id="test-thread-1")
    
    print("\n--- Agent Response ---")
    print(response.text)
    print("------------------------")