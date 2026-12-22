from datetime import UTC, datetime, timedelta
from uuid import UUID

import jwt

ALGORITHM = "HS256"
MIN_SECRET_LENGTH = 32


class InvalidToken(ValueError):
    pass


class TokenService:
    """В токене только id пользователя.

    Группы читаются из БД на каждый запрос, поэтому отзыв прав действует сразу,
    а не после истечения токена.
    """

    def __init__(self, secret: str) -> None:
        if len(secret) < MIN_SECRET_LENGTH:
            raise RuntimeError(f"JWT_SECRET должен быть не короче {MIN_SECRET_LENGTH} символов")
        self._secret = secret

    def issue(self, user_id: UUID, ttl: timedelta = timedelta(hours=8)) -> str:
        payload = {"sub": str(user_id), "exp": datetime.now(UTC) + ttl}
        return jwt.encode(payload, self._secret, algorithm=ALGORITHM)

    def user_id(self, token: str) -> UUID:
        try:
            payload = jwt.decode(
                token,
                self._secret,
                algorithms=[ALGORITHM],
                options={"require": ["exp", "sub"]},
            )
            return UUID(payload["sub"])
        except (jwt.PyJWTError, ValueError) as error:
            raise InvalidToken("Недействительный токен") from error
