// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAILMCommon
import Foundation
import Testing

@testable import llm_server

@Suite("Request shape checks")
struct RequestShapeTests {
    private func request(_ json: String) throws -> ChatCompletionRequest {
        try JSONDecoder().decode(ChatCompletionRequest.self, from: Data(json.utf8))
    }

    @Test("Empty messages is a bad request")
    func emptyMessages() throws {
        let empty = try request(#"{"messages":[]}"#)
        #expect(throws: ServerError.self) {
            try checkRequestShape(empty)
        }
    }

    @Test("n other than 1 is a bad request; absent or 1 passes")
    func choicesCount() throws {
        for (json, shouldThrow) in [
            (#"{"messages":[{"role":"user","content":"Hi"}]}"#, false),
            (#"{"messages":[{"role":"user","content":"Hi"}],"n":1}"#, false),
            (#"{"messages":[{"role":"user","content":"Hi"}],"n":0}"#, true),
            (#"{"messages":[{"role":"user","content":"Hi"}],"n":2}"#, true),
            (#"{"messages":[{"role":"user","content":"Hi"}],"n":-1}"#, true),
        ] {
            let req = try request(json)
            if shouldThrow {
                #expect(throws: ServerError.self) {
                    try checkRequestShape(req)
                }
            } else {
                try checkRequestShape(req)
            }
        }
    }
}
