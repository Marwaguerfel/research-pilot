.PHONY: run test install deploy

run:
	streamlit run app.py

test:
	pytest tests/ -v

install:
	pip install -r requirements.txt

deploy:
	git push space main
