# Proposal: accept JSON bodies on /v1/images/edits

Draft text for an upstream llama-swap issue/PR. Not submitted; nothing has been posted.

## Problem

`internal/server/server.go` lists `/v1/images/edits` in `modelPostFormRoutes`, so
`normalizeBodyContentType` treats it as multipart only. A JSON edit request
(`{"model": ..., "prompt": ..., "images": [{"image_url": "data:image/png;base64,..."}]}`) gets
`400 no model id could be identified: this endpoint expects multipart/form-data`. OpenAI's
`gpt-image-*` edit endpoint takes JSON with image references as well as multipart, and servers
such as Radiance accept both.

## Change

In `bodyKindForPath`, return `bodyJSON` for `/v1/images/edits`. A multipart request is untouched
(the normalizer returns early for `multipart/form-data`), and the JSON path relabels a JSON object
as `application/json` so model lookup and request filters work on it. About five lines plus a
test that a JSON edit routes by its `model` field and a multipart edit still routes by the form.

## Workaround in use

JSON edits go to `/upstream/<model>/v1/images/edits`; multipart edits use `/v1/images/edits`.
