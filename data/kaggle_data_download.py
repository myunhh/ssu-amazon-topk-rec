import kagglehub

# 로그인 (최초 1회 또는 세션 인증용)
kagglehub.login()

# Download latest version
path = kagglehub.competition_download('ssu-data-science-amazon-top-k-recommendation')

print("Path to competition files:", path)