"""
@Author:哇哈哈先生
@Time:2026/8/28
@Desc:
"""
from pymongo import MongoClient

client = MongoClient(
    host="192.168.6.170",
    port=27018,
    username="admin",
    password="123456",
    authSource="admin",
    serverSelectionTimeoutMS=5000,
)

client.admin.command("ping")
print("MongoDB 认证成功")

db = client["mydb"]
collection = db["students"]

result = collection.insert_one({
    "name": "张三",
    "age": 18,
})

print("写入成功：", result.inserted_id)
