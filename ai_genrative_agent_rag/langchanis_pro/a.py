# cerate function fetch today date and time and return it as string
from datetime import datetime

def fetch_today_date_time() -> str:
    
    now = datetime.now()

    return now.strftime("%Y-%m-%d %H:%M:%S")    


a = fetch_today_date_time()
print(a)