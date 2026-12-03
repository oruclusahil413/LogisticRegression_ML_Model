import numpy as np
import random
import os
from datetime import datetime

m=50

x_train = np.zeros((m, 1), dtype=int)
y_train = np.zeros((m, 1), dtype=int)


for j in range(m):
    x_train[j] = random.randint(1,100)
    y_train[j] = random.randint(0,1)

x_train = np.sort(x_train,axis=0)
y_train = np.sort(y_train,axis=0)

Train_Data = np.hstack((x_train, y_train))

if __name__ == "__main__":
    save_data = input("CSV kimi yadda saxlamaq üçün 1 daxil edin: ")
    if save_data == "1":
        folder = os.path.join("Data")
        os.makedirs(folder, exist_ok=True)

        now = datetime.now().strftime("%d-%H-%S")
        file_path = os.path.join(folder, f"{now}.csv")

        np.savetxt(
            file_path,
            Train_Data,
            delimiter=",",
            fmt="%d",
            header="X,Y",
            comments=""
        )
        print("Yadda saxlanıldı:", os.path.abspath(file_path))

print(x_train)
print(y_train)

