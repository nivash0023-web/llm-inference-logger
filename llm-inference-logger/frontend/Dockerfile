FROM nginx:alpine

COPY index.html /usr/share/nginx/html/index.html

# Replace localhost API URL with backend service URL at build/runtime
RUN sed -i "s|http://localhost:8000|http://backend:8000|g" /usr/share/nginx/html/index.html || true

EXPOSE 80
