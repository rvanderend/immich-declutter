import pytest

from immich import Immich, NoThumbnail, NotFound


class Resp:
    content, headers = b"", {}

    def __init__(self, data, status=200, text=""):
        self.data, self.status_code, self.text = data, status, text

    def json(self):
        return self.data

    def raise_for_status(self):
        pass


def client(permissions):
    im = Immich("http://i", "k")
    routes = {"/api-keys/me": {"permissions": permissions}, "/search/metadata": {"assets": {"items": []}}}
    im.session.request = lambda method, url, **kw: Resp(routes[url.removeprefix(im.base)])
    return im


def test_check_access_reports_missing_permission():
    im = client(["asset.read", "asset.view", "album.read", "album.create"])
    with pytest.raises(PermissionError, match="albumAsset.create"):
        im.check_access()


@pytest.mark.parametrize("perms", [["all"], ["asset.read", "asset.view", "album.read", "album.create",
                                             "albumAsset.create"]])
def test_check_access_ok(perms):
    client(perms).check_access()


def with_thumbnails(answers):
    """Client whose library holds one photo per answer; each answer is the thumbnail response."""
    im = Immich("http://i", "k")
    ids = [f"a{n}" for n in range(len(answers))]
    routes = {"/api-keys/me": Resp({"permissions": ["all"]}),
              "/search/metadata": Resp({"assets": {"items": [{"id": i} for i in ids]}}), "/assets/a0/ocr": Resp([])}
    routes |= {f"/assets/{i}": Resp({}) for i in ids}
    routes |= {f"/assets/{i}/thumbnail": a for i, a in zip(ids, answers)}
    im.session.request = lambda method, url, **kw: routes[url.removeprefix(im.base)]
    return im


MISSING = Resp({}, 404, '{"message":"Asset media not found"}')
FORBIDDEN = Resp({}, 400, '{"message":"Not found or no asset.view access"}')


def test_missing_thumbnail_is_not_a_permission_problem():
    with_thumbnails([MISSING, Resp({})]).check_access()  # one damaged photo is no reason to stop
    with pytest.raises(NoThumbnail, match="check the Immich log"):
        with_thumbnails([MISSING, MISSING]).check_access()
    with pytest.raises(PermissionError, match="asset.view"):
        with_thumbnails([FORBIDDEN]).check_access()


def test_thumbnail_errors_are_told_apart():
    with pytest.raises(NoThumbnail):
        with_thumbnails([MISSING]).thumbnail("a0")
    with pytest.raises(NotFound):
        with_thumbnails([FORBIDDEN]).thumbnail("a0")
