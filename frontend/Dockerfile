FROM node:20-slim

WORKDIR /app

COPY package.json .
RUN npm install

COPY . .

EXPOSE 5173

ENV BACKEND_URL=http://backend:8000

CMD ["npm", "run", "dev"]
